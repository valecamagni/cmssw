#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"

#include "DataFormats/Common/interface/View.h"
#include "DataFormats/HepMCCandidate/interface/GenParticle.h"
#include "DataFormats/HepMCCandidate/interface/GenParticleFwd.h"

#include "DataFormats/Math/interface/deltaR.h"
#include "CommonTools/Utils/interface/PtComparator.h"
#include "DataFormats/TauReco/interface/PFTau.h"

#include <vector>
#include <iostream>

class GenTauProducer : public edm::global::EDProducer<> {
public:
  GenTauProducer(const edm::ParameterSet& params)
      : srcGenParticles_(consumes<reco::GenParticleCollection>(
            params.getParameter<edm::InputTag>("srcGenParticles"))),
        pTComparator_() {
    produces<reco::GenParticleCollection>();
  }

  ~GenTauProducer() override {}

  void produce(edm::StreamID, edm::Event& evt, const edm::EventSetup&) const override {
    edm::Handle<reco::GenParticleCollection> genParticles;
    evt.getByToken(srcGenParticles_, genParticles);

    auto genTaus = std::make_unique<reco::GenParticleCollection>();

    for (size_t idx = 0; idx < genParticles->size(); ++idx) {
      const reco::GenParticle& part = (*genParticles)[idx];

      // Keep only decaying taus
      if (!(abs(part.pdgId()) == 15 && part.status() == 2))
        continue;

      reco::Candidate::LorentzVector fullP4;
      std::vector<reco::GenParticleRef> daughters;

      // Build full p4 from all daughters (visible + neutrinos)
      for (const reco::GenParticleRef& dau : part.daughterRefVector()) {
        fullP4 += dau->p4();
        daughters.push_back(dau);
      }

      bool hasMuon = false;
      bool hasElectron = false;

      for (const auto& dau : daughters) {
          int pdg = abs(dau->pdgId());
          if (pdg == 13) hasMuon = true;   // muon
          if (pdg == 11) hasElectron = true; // electron
      }

      //if (hasMuon || hasElectron)
      //    continue;  // skip leptonic taus


      int decayType = 0; // 0 = hadronic, 1 = muon, 2 = electron

      if (hasMuon) decayType = 1;
      else if (hasElectron) decayType = 2;
      else decayType = 0;

      // If no daughters were found, fallback to the tau's own p4
      if (daughters.empty()) {
        fullP4 = part.p4();
      }

      // Infer decay mode from visible daughters
      int decayMode = -1; // sentinel value

      if (decayType == 0) {
          int nCharged = 0;
          int nPi0 = 0;

          for (const auto& dau : daughters) {
              const int pdg = abs(dau->pdgId());
              if (pdg == 211 || pdg == 321) nCharged++;
              if (pdg == 111 || pdg == 310) nPi0++;
          }

          if (nCharged == 1 && nPi0 == 0) decayMode = reco::PFTau::kOneProng0PiZero;
          else if (nCharged == 1 && nPi0 == 1) decayMode = reco::PFTau::kOneProng1PiZero;
          else if (nCharged == 1 && nPi0 == 2) decayMode = reco::PFTau::kOneProng2PiZero;
          else if (nCharged == 3 && nPi0 == 0) decayMode = reco::PFTau::kThreeProng0PiZero;
          else if (nCharged == 3 && nPi0 == 1) decayMode = reco::PFTau::kThreeProng1PiZero;
          else decayMode = reco::PFTau::kRareDecayMode;
      }


      // status encoding:
      // 0–5   → hadronic decayMode (PFTau)
      // 100   → muonic tau
      // 200   → electronic tau
      int status;

      if (decayType == 0) {
          status = decayMode;
      } else if (decayType == 1) {
          status = 100;
      } else if (decayType == 2) {
          status = 200;
      }

      int pdgId = part.pdgId();

      // Store decay mode in status flag
      reco::GenParticle genTau(part.charge(), fullP4, part.vertex(),
                               pdgId, status, true);

      // Add mother
      genTau.addMother(reco::GenParticleRef(genParticles, idx));

      // Add ALL daughters (including neutrinos)
      for (const auto& dref : daughters) {
        genTau.addDaughter(dref);
      }

      genTaus->push_back(genTau);
    }

    // Sort by pT
    std::sort(genTaus->begin(), genTaus->end(), pTComparator_);

    evt.put(std::move(genTaus));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("srcGenParticles", edm::InputTag("genParticles"));
    descriptions.add("genTaus", desc);
  }

private:
  const edm::EDGetTokenT<reco::GenParticleCollection> srcGenParticles_;
  const GreaterByPt<reco::GenParticle> pTComparator_;
};

#include "FWCore/Framework/interface/MakerMacros.h"
DEFINE_FWK_MODULE(GenTauProducer);
