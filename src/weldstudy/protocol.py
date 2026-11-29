"""Administrative v0.7 contract; evidence artifacts are reviewed separately."""
import argparse
import json
from pathlib import Path

PARAMS = ["max_steps", "batch_size", "input_size", "optimizer", "learning_rate",
          "temperature", "weight_decay", "augmentation_spec", "pretrained_weights_sha256",
          "analysis_spec_sha256", "split_manifest_sha256", "taxonomy_sha256",
          "group_mapping_sha256", "dataset_audit_sha256", "checkpoint_rule", "primary_contrast",
          "model_view_manifest_sha256", "private_reference_sha256", "posthoc_unlock_rule"]
GATES = ["dataset_audit_passed", "taxonomy_review_passed", "source_groups_verified",
         "duplicate_review_passed", "usage_permission_confirmed", "pilot_protocol_frozen",
         "real_image_pilot_passed", "training_implementation_validated",
         "test_labels_locked", "analysis_spec_frozen", "training_label_isolation_verified",
         "posthoc_evaluation_plan_frozen"]


def issues(c):
    out = []
    if not str(c.get("version", "")).startswith("0.7"):
        out.append("Unsupported protocol version: active research requires v0.7; v0.4/v0.5/v0.6 are historical")
    if c.get("status") != "FROZEN":
        out.append("Protocol has not been frozen")
    for k in PARAMS:
        if c.get(k) is None or c.get(k) == "":
            out.append(f"Unspecified parameter: {k}")
    for k in GATES:
        if c.get(k) is not True:
            out.append(f"Gate not passed: {k}")
    k = c.get("cluster_k")
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        out.append("Specify a valid cluster_k after taxonomy/calibration review; do not inherit K=2")
    if c.get("cluster_k_policy") not in {"known_k_disclosed", "unlabeled_calibration_frozen_rule"}:
        out.append("Specify and disclose cluster_k_policy")
    if c.get("source_film_mapping_required") is not True:
        out.append("Verified source-connected groups are required by the research agreement")
    if c.get('selection_label_use_disclosed') is not True:
        out.append('Disclose source-label-assisted candidate selection')
    if c.get('learning_label_access')!='IMAGES_ONLY_REFERENCE_AFTER_FROZEN_RESULTS':
        out.append('Learning must use images only and reference labels after frozen results')
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args()
    result = issues(json.loads(Path(a.config).read_text()))
    print(json.dumps({"ready_for_training": not result, "issues": result,
                      "scope": "Administrative contract check; evidence artifacts require review; no trainer is executed"},
                     ensure_ascii=False, indent=2))
    raise SystemExit(2 if result else 0)
