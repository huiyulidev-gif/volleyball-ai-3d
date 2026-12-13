# GVHMR + Mink MoCap Pipeline Setup Guide

## 1. 분리된 WSL2 Python 환경 (기존 `~/mjx`와 충돌 없음)
- **`~/gvhmr_env` (Python 3.10.22)**: GVHMR 비디오 → SMPL-X 추출 전용 (`~/GVHMR`)
  - SimpleVO가 기본 활성화됨 (`--use_dpvo` 미지정 시 DPVO 없이 동작).
  - RTX 4060 8GB 저메모리 운용: 720p 이하 영상 / 10초(300프레임) 단위 분할, 필요 시 `--static_cam` 옵션 사용 및 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 설정.
- **`~/mink_env` (Python 3.12.3)**: `mink` + `mujoco` 미분 IK 리타게팅 및 접지 QA 게이트 전용.

## 2. `SMPLX_NEUTRAL.npz` 및 GVHMR 체크포인트 수동 배치 (3줄 안내)
라이선스 동의가 필요한 SMPL-X 파일은 아래 경로에 직접 넣어 주세요:
1. https://smpl-x.is.tue.mpg.de/ 에서 회원가입·라이선스 동의 후 `SMPLX_NEUTRAL.npz`를 다운로드합니다.
2. 파일을 WSL2 경로 `/home/msi/GVHMR/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz` 에 복사합니다.
3. (선택) GVHMR 사전학습 가중치(`gvhmr_siga24_release.ckpt`, `hmr2`, `vitpose`, `yolo`)를 `/home/msi/GVHMR/inputs/checkpoints/` 하위에 배치한 뒤 `~/gvhmr_env/bin/python tools/demo/demo.py --video <video.mp4>` 를 실행합니다.

## 3. 즉시 테스트 가능한 공개 CMU MoCap BVH 샘플
SMPL-X 없이도 즉시 리타게팅 파이프라인을 검증할 수 있도록 `mocap_pipeline/samples/`에 3개 샘플을 배치했습니다:
- `cmu_run.bvh` (Subject 09_01, 달리기)
- `cmu_jump.bvh` (Subject 16_01, 점프)
- `cmu_turn.bvh` (Subject 02_03, 달리기/회전)

실행 예시 (WSL2):
```bash
~/mink_env/bin/python mocap_pipeline/retarget_to_volley.py \
  --input mocap_pipeline/samples/cmu_run.bvh \
  --category locomotion \
  --clip-name cmu_run
```
