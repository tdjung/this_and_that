# deepseek_v41: DeepSeek-V4.1-Flash 서빙 (vLLM 커뮤니티 포크 docker, L40S × 8)

L40S 8장 서버 한 대에 DeepSeek-V4.1-Flash 인스턴스 하나(TP8)를 올리는 스크립트입니다.
모든 명령은 이 `deepseek_v41/` 폴더에서 실행합니다.

| 파일 | 내용 |
|---|---|
| `run_deepseek_v41.sh` | 포크 이미지로 서버를 docker 실행 (`start`/`stop`/`logs`/`status`, 기본 포트 8000) |

## 실행 순서

```bash
# 1. 모델 다운로드 (공식 체크포인트, 약 510GB)
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/DeepSeek-V4.1-Flash-1214

# 2. 서버 실행 (GPU 8장 전부, 호스트 포트 8000). 로딩에 8~10분
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214 bash run_deepseek_v41.sh start
#    이미지 태그 바꾸기 → IMAGE=ghcr.io/yhfgyyf/vllm-deepseek-v4-sm89:<태그> ...
#    포트·이름 바꾸기   → PORT=8001 NAME=deepseek-2 ...
bash run_deepseek_v41.sh status | logs | stop

# 3. 확인
curl --noproxy '*' http://127.0.0.1:8000/v1/models
```

## 알아둘 점

- **이미지는 공식 vLLM이 아닙니다.** 메인라인 vLLM은 이 모델을 Ada(SM89, L40S)에서 지원하지 않아서
  개인이 관리하는 포크 [yhfgyyf/vllm-deepseek-v4-sm89](https://github.com/yhfgyyf/vllm-deepseek-v4-sm89)를 씁니다.
  검증되지 않은 이미지로 취급해서, 컨테이너에는 프록시 변수를 주지 않고(빈 값으로 덮어씀) 오프라인으로 돌리며,
  모델 폴더만 읽기 전용으로 붙이고 권한 상승을 막습니다. 호스트 방화벽은 건드리지 않습니다.
- **기본 플래그는 8× L40S 검증 보고([이슈 #124](https://github.com/yhfgyyf/vllm-deepseek-v4-sm89/issues/124)) 값입니다.**
  텍스트 전용, 최대 컨텍스트 65,536, 동시 8개, 프리픽스 캐싱과 투기적 디코딩은 꺼져 있습니다.
  먼저 이 구성으로 부팅을 확인한 뒤 스크립트의 OPTIONAL 주석에 있는 옵션을 하나씩 켭니다.
- **확인되지 않은 것**: 1214 체크포인트가 기본 이미지 태그에서 올라가는지(검증 보고는 초기 V4.1-Flash 기준),
  L40S에서의 실제 처리량. 이 스크립트 자체도 GPU 서버에서 실행해 본 것이 아닙니다.
- **호스트 RAM 256GB 이상**이 필요합니다. Engram 테이블 약 189GiB가 호스트 메모리에 고정됩니다.
- GPU 메모리 여유가 거의 없습니다. 같은 서버의 다른 컨테이너가 GPU를 쓰고 있으면 로딩에서 실패합니다.
