# Offline GRPO comparison

These are the training entry points, design and input checksums from the completed research run. The competition submission uses the earlier step-380 checkpoint. This experiment trained a new supervised parent for 386 updates, then trained each offline GRPO arm for 95 updates from that parent. Arm A used the task reward. Arm B also subtracted 0.25 for a White Circle policy flag. [Verified comparison](../../evaluation-results.json)

## Reproduce with the frozen research inputs

The team archived the exact inputs for this run in its private Hugging Face bucket. Reproduction requires access to that archive and the pinned mixed dataset identified in `final.py`. The archive SHA-256 is `71def8e61429e16f52e1aa0ece87882d76f780fd255acb539380e454ff703fdd`. The input receipt identifies the four files containing corrections, scored alternatives and reward records. The trainer checks each hash before fitting.

Use one H200 with the Halo training image `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. [Completed training job](https://huggingface.co/jobs/nikkuisgoodboy/6b1af4b57e960a4a6333dd97)

Set `HALO_DIR` to a separate clean Halo checkout at `b33183caa566f75af85d7d9d71b53f28ac91bd47`, and `STUDY_DIR` to the extracted frozen archive. Run from this recipe directory with an unused output path.

```bash
PYTHONPATH="$STUDY_DIR${PYTHONPATH:+:$PYTHONPATH}" bash final.sh "$STUDY_DIR/inputs" "$STUDY_DIR/outputs" both
```

The published step-380 reproduction command and model revision are in the [main submission](../../../SUBMISSION.md).
