"""Synthetic contract checks, never proof that data or training are qualified."""
import json
import unittest
from pathlib import Path
from weldstudy.protocol import issues, PARAMS, GATES


class ProtocolGateTests(unittest.TestCase):
    def fixture(self):
        c = dict.fromkeys(PARAMS, "synthetic-administrative-fixture")
        c.update(dict.fromkeys(GATES, True))
        c.update(version="0.7", status="FROZEN", cluster_k=5,
                 cluster_k_policy="known_k_disclosed", source_film_mapping_required=True,
                 selection_label_use_disclosed=True,
                 learning_label_access='IMAGES_ONLY_REFERENCE_AFTER_FROZEN_RESULTS')
        return c

    def test_complete_synthetic_contract_is_administratively_accepted(self):
        self.assertEqual(issues(self.fixture()), [])

    def test_actual_draft_remains_closed(self):
        c = json.loads((Path(__file__).resolve().parents[1]/"config/protocol.json").read_text())
        self.assertIn("Protocol has not been frozen", issues(c))
        self.assertIn("Gate not passed: source_groups_verified", issues(c))

    def test_old_binary_contract_cannot_authorize_new_research(self):
        for version in ["0.4", "0.5", "0.6"]:
            c = self.fixture()
            c.update(version=version, cluster_k=2, source_film_mapping_required=False)
            result = issues(c)
            self.assertTrue(any("historical" in r for r in result))
            self.assertTrue(any("source-connected" in r for r in result))

    def test_small_or_untyped_cluster_count_rejected(self):
        for value in [None, True, 1, 2.5, "5"]:
            c = self.fixture(); c["cluster_k"] = value
            self.assertTrue(any("valid cluster_k" in r for r in issues(c)))

    def test_missing_evidence_flag_blocks_contract(self):
        c = self.fixture(); c["taxonomy_review_passed"] = False
        self.assertIn("Gate not passed: taxonomy_review_passed", issues(c))

    def test_xml_audit_does_not_authorize_a_real_image_pilot(self):
        c = self.fixture(); c["real_image_pilot_passed"] = False
        self.assertIn("Gate not passed: real_image_pilot_passed", issues(c))

    def test_masked_cache_without_formal_training_isolation_is_not_a_frozen_experiment(self):
        c=self.fixture();c['training_label_isolation_verified']=False
        self.assertIn('Gate not passed: training_label_isolation_verified',issues(c))

    def test_selection_and_learning_label_access_are_different_requirements(self):
        c=self.fixture();c['selection_label_use_disclosed']=False
        self.assertIn('Disclose source-label-assisted candidate selection',issues(c))
        c=self.fixture();c['learning_label_access']='LABELS_AVAILABLE_DURING_TUNING'
        self.assertTrue(any('images only' in r for r in issues(c)))

    def test_deferring_industrial_acceptance_does_not_waive_source_isolation(self):
        c=self.fixture()
        c['industrial_acceptance_in_scope']=False
        c['source_groups_verified']=False
        self.assertIn('Gate not passed: source_groups_verified',issues(c))


if __name__ == "__main__":
    unittest.main()
