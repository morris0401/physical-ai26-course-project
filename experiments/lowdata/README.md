# Evaluation-guided data collection for Toy Blocks Collection

Course project (Entry Level). We train ACT on small demonstration sets, evaluate it in simulation, find
where it fails, and record new demonstrations there. Every targeted round has a control that receives the
same number of randomly placed demonstrations.

## Results

Formal evaluation: `eval/toy_blocks_collection_eval.py` unchanged, seeds 101 and 202, 50 episodes each. Every
policy sees the same 100 scenes.

| Policy | Demos | Steps | Dev (seeds 42, 43) | Formal | Wilson 95% CI |
|---|---|---|---|---|---|
| L0-20 | 20 random | 40k | 17/40 | 54/100 | 44-63% |
| L1-R-40 | L0-20 + 20 random | 40k | 34/40 | 84/100 | 76-90% |
| L1-T-40 | L0-20 + 20 targeted | 40k | 29/40 | 80/100 | 71-87% |
| L2-R-60 | L1-R-40 + 20 random | 40k | 25/40 | 75/100 | 66-82% |
| **L2-T-60** | L1-T-40 + 20 targeted | 40k | 36/40 | **96/100** | 90-98% |
| M0 (reference) | 151 random | 40k | 38/40 | 98/100 | 93-99% |
| M0 (reference) | 151 random | 80k | 39/40 | 96/100 | 90-98% |

Development rollouts only: L0-40 37/40, L1-R-80 34/40. M0 at 40k steps was evaluated on the formal
seeds after the other formal results were known, to compare at equal training steps.

Each dataset was used for one training run (training seed 42), so the comparisons describe these checkpoints.
Rerunning the same checkpoint and seed can change individual episodes. M0 was trained first; the low-data
experiment followed because M0 left little room for improvement. The second targeted round was redesigned
after the development results of the first, before any formal rollout.

## Changes to the course code

- `packages/simulator/.../toy_blocks_collection_env_cfg.py` (collection only): blocks centred on the evaluation
  areas with +-4 cm, wider light ranges, names and colours mentioned equally often. `TOYBLOCKS_TARGET` narrows
  the ranges for one recording run.
- `scripts/datagen/generate.py`: `--failure_dir` logs every attempt and keeps videos of failed ones.
- `scripts/rollout.py`: per-block outcomes in the log, and `--video_dir` for one video per episode.
- `my_specs/`: two axes, object position (three blocks) and lighting; 3x3 cells each, at least 3 episodes per cell.
- `eval/` is unchanged.

## Reproduce

Set up both environments as in `docs/getting_started.md`. Replace `<USER>` with your Hugging Face user name.

1. **Record** (simulator environment). `--num_demos` counts attempts; only successes are saved.

   ```bash
   python scripts/datagen/generate.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_envs 1 --device cuda \
     --headless --enable_cameras --record --use_lerobot_recorder --lerobot_dataset_repo_id <USER>/toyblocks-d0-a \
     --num_demos 65 --seed 2001
   ```

   D0 uses seeds 2001-2004 and D1-R 3001-3003, both with `TOYBLOCKS_TARGET` unset. For the targeted rounds, take
   `target`, `attempts` and `seed` of each batch from `l1t_batches.json` and `l2t_batches.json`, and set
   `TOYBLOCKS_TARGET` to the batch's `target` JSON.

2. **Build the training sets** (general environment): `make_subsets.py` (L0-20, L0-40; order fixed in
   `manifest.json`), `make_l1r.py`, `make_l1t.py`, `make_l2r.py`, `make_l2t.py`. The finished sets are on Hugging
   Face, so this step can be skipped.

3. **Verify**:

   ```bash
   uv run python scripts/store.py ingest --dataset datasets/<USER>/toyblocks-l2t-60
   uv run python scripts/store.py verify --store stores/toyblocks-l2t-60 \
     --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl
   ```

4. **Train** (one H200, about 70 minutes for 40k steps; M0 uses `--steps=80000`):

   ```bash
   lerobot-train --dataset.repo_id=Morris0401/toyblocks-l2t-60 --policy.type=act --policy.device=cuda \
     --policy.push_to_hub=false --policy.chunk_size=100 --policy.n_action_steps=100 \
     --policy.optimizer_lr=2e-5 --policy.optimizer_lr_backbone=1e-5 --batch_size=32 --steps=40000 \
     --save_freq=10000 --log_freq=200 --num_workers=8 --seed=42 \
     --output_dir=outputs/train/act_l2t_60 --job_name=act_l2t_60
   ```

5. **Evaluate** (simulator environment), once per seed:

   ```bash
   python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act \
     --policy_checkpoint_path=<pretrained_model folder> --device=cuda --enable_cameras --headless \
     --step_hz 1000 --seed=101 --eval_rounds=50
   ```

6. **Analyse**: `store.py compare` with the rollout log, then `analyze_formal.py`, `export_formal.py` and
   `density_holm.py`. `results/` holds every formal episode, the start positions of every training demonstration,
   and the printed tables. The two
   `m0_40k_formal_s*.jsonl` files are the logs of M0 at 40k steps. `grasp_replays.json` holds the gripper position
   at the first closing in separate replays of the test scenes (cm, measured from the centre of the green block's
   area, away from the arm); these replays are for analysis and do not change the scores.

## Data and checkpoints

Everything is on Hugging Face. The `v3.0` tag of each dataset marks the data as used for training; later commits
only add the dataset card. The datasets are nested, so their episode counts must not be added up.

| Name | Link | Demos | Commit |
|---|---|---|---|
| D-def | [dataset](https://huggingface.co/datasets/Morris0401/toyblocks-def) | 9 | `1b07abbc4bb523e5d6313d496c916df7cdd17b88` |
| D0 | [dataset](https://huggingface.co/datasets/Morris0401/toyblocks-d0) | 151 | `1a7e23e9af03769f12257bfbde73e406e79dd5a0` |
| L0-20 | [dataset](https://huggingface.co/datasets/Morris0401/toyblocks-l0-20) | 20 | `334a3a7e337d0c87f268555ed7179e1727b5a707` |
| L0-40 | [dataset](https://huggingface.co/datasets/Morris0401/toyblocks-l0-40) | 40 | `1dee7a859f085f0cd5963451c3f05418f3c00072` |
| L1-R-40 | [dataset](https://huggingface.co/datasets/Morris0401/toyblocks-l1r-40) | 40 | `5436845ab43f466c87001a056c41de7f45f0bee3` |
| L1-R-80 | [dataset](https://huggingface.co/datasets/Morris0401/toyblocks-l1r-80) | 80 | `41de6113342b73042a27f7525e94fe1019045917` |
| L1-T-40 | [dataset](https://huggingface.co/datasets/Morris0401/toyblocks-l1t-40) | 40 | `8ea689744cffbedca61fa521279b05b9131dbc48` |
| L2-R-60 | [dataset](https://huggingface.co/datasets/Morris0401/toyblocks-l2r-60) | 60 | `895451a878fbec80581f7ffe2959da99f8b8ee26` |
| L2-T-60 | [dataset](https://huggingface.co/datasets/Morris0401/toyblocks-l2t-60) | 60 | `b698dd674fa2a23e8fa3b31cdd2bc70ca220152b` |
| L2-T-60 | [checkpoint](https://huggingface.co/Morris0401/act-toyblocks-l2t-60) | 60 | `ce0801010fe1847d46a03d0c0488807fc7fedcd7` |
| L2-R-60 | [checkpoint](https://huggingface.co/Morris0401/act-toyblocks-l2r-60) | 60 | `10f220724ac886f0dd442515b471be55c394123e` |
| L1-T-40 | [checkpoint](https://huggingface.co/Morris0401/act-toyblocks-l1t-40) | 40 | `75a75c55b17f1629208e0c9f74151d3e2be5bde6` |
| L1-R-40 | [checkpoint](https://huggingface.co/Morris0401/act-toyblocks-l1r-40) | 40 | `5052be61055c805a6f7a3a42540720f1d60088e0` |
| L0-20 | [checkpoint](https://huggingface.co/Morris0401/act-toyblocks-l0-20) | 20 | `e403b712ac5e29e122c721b5c61d609db2a5a7f9` |
| M0, 40k steps | [checkpoint](https://huggingface.co/Morris0401/act-toyblocks-m0-d0-40k) | 151 | `4b6ab10888bf987d1de2a16c64287c756bb64757` |
| M0, 80k steps | [checkpoint](https://huggingface.co/Morris0401/act-toyblocks-m0-d0) | 151 | `a7f397591a408bb6626b51f8e935dce3e88e2832` |
