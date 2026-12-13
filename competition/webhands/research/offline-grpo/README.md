# Offline GRPO comparison

These are the training entry points, design and input checksums from the completed research run. The competition submission uses the earlier step-380 checkpoint. This experiment trained a new supervised parent for 386 updates, then trained each offline GRPO arm for 95 updates from that parent. Arm A used the task reward. Arm B also subtracted 0.25 for a White Circle policy flag. [Verified comparison](../../evaluation-results.json)

## Check the public inputs on CPU

Run these commands in this recipe directory using Bash and Python 3.12 with `datasets` and `huggingface_hub` installed. The [public input package](https://huggingface.co/datasets/nikkuisgoodboy/webhands-offline-grpo) and [Phase 1 data](https://huggingface.co/datasets/nikkuisgoodboy/webhands-phase1) support anonymous downloads. Use a fresh working directory for each run.

```bash
set -euo pipefail
study="$(mktemp -d)"
curl -fL 'https://huggingface.co/datasets/nikkuisgoodboy/webhands-offline-grpo/resolve/a21aea8e4a5ed9478c0f87e8c5f16984c24abd3f/offline-grpo-inputs.tar.gz' -o "$study/inputs.tar.gz"
echo "322101b480884d10fcf6cb9be09b3e89657dc17458f4bd361d224d13dfaeca13  $study/inputs.tar.gz" | sha256sum -c -
tar -xzf "$study/inputs.tar.gz" -C "$study"
python3 final.py "$study/inputs" "$study/check" both --verify-only
```

The trainer appends the 160 synthetic rows to 12,146 Phase 1 rows and checks the SHA-256 of the reconstructed 12,306-row file. It adds 32 corrections for 12,338 supervised training rows. Expect 381 validation rows and 95 matched groups of four actions. The check verifies the rewards, including the two policy penalties, without contacting a policy service.

The [original receipt](training-inputs.json) records the frozen experiment. The original archive stays private because it also contained job infrastructure and provider metadata. The public archive preserves the exact A and B rows, corrections, design and recipe. Its reward audit keeps each verdict and removes provider identifiers. The enclosed receipt omits the collection job ID and pins the sanitized audit. The trainer verifies that receipt and each input before fitting.

## Train the comparison

Use one H200 with the Halo training image `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. From the same shell and recipe directory, prepare a separate Halo checkout at the original base commit.

```bash
export HALO_DIR="$study/halo"
git clone --single-branch --branch competition https://github.com/whitecircle/halo.git "$HALO_DIR"
git -C "$HALO_DIR" checkout --detach b33183caa566f75af85d7d9d71b53f28ac91bd47
bash final.sh "$study/inputs" "$study/outputs" both
```

The published step-380 reproduction command and model revision are in the [main submission](../../../SUBMISSION.md).
