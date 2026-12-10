# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, openrouter
- Team lead: @NovusEdge
- Branch of the public fork that holds the final code: work

## What changed and why

[Draft for the owner to rewrite.] A harness and a post-trained Ministral 3 8B port single-pass Shadertoy GLSL fragment shaders to Godot 4 canvas_item shaders. Each port is rendered beside the original on Mesa llvmpipe and passes only if the pixels match; compiler and render errors go back to the model for up to two retries. Training data comes from a shader generator, a teacher model and the renderer's own verdicts: LoRA SFT with Halo. The code is in `postluminal/`.

## Result

Shipped model: SFT-C, LoRA SFT on 5,610 rows (`NovusEdge/postluminal-ports`), merged. Pass rates are first attempts at temperature 0 unless the row says otherwise; the base model is the unmodified Ministral 3 8B on the same items and prompt.

Real shaders come first, because the fresh items are the strongest number and the least telling. Set 3 is 27 real shaders from three open-source libraries (paper-design/shaders, Radiant and the ShaderEditor examples), adapted only as far as needed to take Shadertoy's inputs. 6 of them need more than the 4,096-token output budget and the model fails 5 of those 6, so the table gives both views. Set 4 is 525 items from a writer the model never trained on. The fresh items come from the same shader generator as the training rows (each holds out one part or construct pair the rows never contain, and no near-duplicate was found), and a rule-based converter alone already passes 62% of them.

| Items | Base | Postluminal |
|---|---|---|
| Set 3, 21 real shaders within the output budget | 9.5% | 81.0% |
| Set 3, all 27 real shaders | 11.1% | 66.7% |
| Set 3, all 27, within 3 attempts | 18.5% | 81.5% |
| Set 4, 525 items, new writer | 59.6% | 95.8% |
| Set 4, within 3 attempts | 69.7% | 98.7% |
| Set 2, 200 teacher-written items | 31.5% | 98.5% |
| Fresh generator items, 1,800 pooled over seeds 1 to 3 (the manifest's `result`) | 27.3% | 99.9% |
| Fresh pooled, within 3 attempts | 45.6% | 100.0% |

General skills, base to Postluminal: instruction following 57.7% to 56.4%, knowledge 62.7% to 65.3%, maths 95.7% to 94.7%, tool calls 63.7% to 73.0%.

`run.minutes` is the measured time of the full command: 50 minutes on one H100 from a clean checkout, including the server's load. The rerun matched every number in the table except set 3's first attempt, where one shader passed a try earlier.

The quick command runs 20 fresh items per seed and set 3's 27 shaders, for a fast check that the setup works. It took about 13 minutes of command time on one H100, plus 2 minutes to load the server. Expected numbers, from the run on Modal: fresh items 20 of 20 on the first attempt for each of seeds 1, 2 and 3 (100%), and set 3 at 66.7% on the first attempt (18 of 27) and 21 of 27 within 3 attempts. Set 3 can move by one shader between runs: a temperature-0 reply differs now and then (the record for the full command has 81.5% within 3 attempts).

```bash
POSTLUMINAL_EVAL_ARGS="--fresh 20 --sets set3" bash postluminal/eval/run.sh NovusEdge/postluminal-ministral-3-8b "1 2 3"
```

## How to reproduce

The eval command, the same for both models, from the checkout root:

```bash
bash postluminal/eval/run.sh NovusEdge/postluminal-ministral-3-8b "1 2 3"
bash postluminal/eval/run.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 "1 2 3"
```

**Expected mode: in-image.** Run the command inside the public Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) beside a vLLM server started from the public vLLM image on the same host. The two modes below differ only in who starts the server.

### In-image mode

Start the server on the GPU host:

```bash
docker run --gpus all --ipc=host -p 8000:8000 --entrypoint vllm public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 serve NovusEdge/postluminal-ministral-3-8b --max-model-len 16384 --enable-auto-tool-choice --tool-call-parser mistral --tokenizer-mode hf --config-format hf --load-format hf
```

Start the Halo container with `--network host`, so `localhost:8000` reaches the server, and run the eval command inside it. Without host networking, set `VLLM_URL=http://<server host>:8000/v1`. The command checks that the server serves the named model with a 16,384-token window and counts the canary prompt as the measured runs did (728 tokens), and refuses anything else.

### Docker-host mode

On a host with Docker and a GPU, run the eval command on the host itself: it starts the server line above as a container and runs the scorer in the Halo image with host networking. This mode's argument construction is tested; it has not been run end to end on a GPU host.

### Host

Scoring renders with Mesa llvmpipe at 256 bits and needs an x86_64 host with AVX2 and FMA; frames were byte-identical across AMD Zen 3 and Zen 5. The command refuses another host. On an ARM GPU node (GH200, GB200), serve there and run the scorer on any x86_64 machine with `VLLM_URL` pointing at the server. The command installs Mesa 25.2.8 from Ubuntu's snapshot `20261206T000000Z`, Godot 4.7.2 and moderngl at run time (about 45 s), so the run needs network access to Ubuntu's snapshot service, GitHub and PyPI.

### Retraining

```bash
bash postluminal/scripts/retrain.sh /tmp/postluminal-retrain
```

This is the training command, inside the Halo image on one H100, from the published rows (`NovusEdge/postluminal-ports`).

## What it builds on

[Draft for the owner to rewrite.] Halo's own SFT script, Godot 4.7.2, Mesa llvmpipe, moderngl and vLLM. The full list is in the writeup's third-party section.

## Limits

[Draft for the owner to rewrite.] Checked on single-pass Shadertoy fragment shaders only: no buffers, textures, sound or cubemaps. A port passes on frames at two sizes and three times per item, so behaviour between those times is not checked. Scoring needs an x86_64 host with AVX2 and FMA. The general-skills check covers instruction following, knowledge, maths and tool calls only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @NovusEdge, 2026-12-06
