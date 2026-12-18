# 12. 수업 AWS 업로드·실행 해결 방안 (Chrome DevTools MCP) · 2026-12-18

**핵심 결론:** 12-08 이후 다른 AI들이 수업 AWS(`ku-bda-07`) 업로드에 막혔던 원인은 ① 일반 Chrome 확장의 OS 파일 선택 창(Finder) 조작 금지 규칙, ② 빈 EBS로 옮긴 뒤 438~590MB 대형 ZIP의 JupyterLab 웹 업로드 병목, ③ Chrome 확장 끊김·`ku-bda-autostop`·10분 감시기 타임아웃이 겹친 데 있다. 해결책은 **Chrome DevTools MCP의 `upload_file`(CDP `DOM.setFileInputFiles`, OS 파일 선택 창 미사용)** + **50MB 이하 경량 ZIP 패키징** + **감시기 시한 현실화 및 터미널 활성 유지**다.

2026-12-18 사용자 결정으로 [AGENTS.md](../../AGENTS.md), [CLAUDE.md](../../CLAUDE.md), [02_state.md](02_state.md)에 CDP `upload_file` 허용 조건을 반영했다. 이 문서는 진단 기록과 표준 절차이며, 실제 AWS 실행·업로드 승인을 대신하지 않는다.

---

## 1. `chrome_devtools` MCP 연결 점검 결과 (2026-12-18 01:59 KST, 읽기 전용)

- 수행 작업: `chrome_devtools` MCP의 읽기 전용 `list_pages` 호출 1회(페이지 조작·클릭·노트북 시작·업로드 없음).
- 확인된 사실:
  - `chrome_devtools` MCP가 별도 빈 프로필이 아니라 **사용자의 로그인된 실제 Chrome 세션에 직접 연결**되어 있다.
  - 열린 탭 목록에서 **AWS 콘솔 홈(`us-east-1`)**, **수업 비용 대시보드**, **Kaggle 대회 페이지**, **수업 LMS 게시판** 탭이 관측됐다.
  - `chrome_devtools` MCP는 `upload_file(pageId, uid, filePaths)` 도구를 제공한다. 이 도구는 OS 파일 선택 창(Finder)을 띄우지 않고, 지정한 로컬 절대 경로 배열을 페이지의 `<input type="file">` 요소에 CDP(`DOM.setFileInputFiles`)로 직접 바인딩한다.

---

## 2. 12-08 이후 다른 AI들이 AWS에서 막힌 4가지 원인

| # | 원인 | 관측된 사고·기록 | 근거 |
|---|---|---|---|
| 1 | **OS 파일 선택 창(Finder) 클릭 사고 및 전면 금지** | 12-08에 일반 Chrome 확장 방식이 Finder 창을 열었다가 이전 파일(`qp-api-connect.command`)을 오업로드함. 이후 파일 선택 창이 금지되면서 자동 업로드가 막히고 사용자 수동 업로드(590MB 약 16분)에 의존하게 됨 | `runs/aws_token_match_dev_20261208_borK5H/AWS_INCIDENT.md`, `AGENTS.md` |
| 2 | **`ku-bda-85 → ku-bda-07` 전환 후 ZIP 비대화** | `ku-bda-85`에서는 EBS에 공용 자산이 있고 공개 모델을 원격 다운로드해 **39~46MB ZIP**만 올렸다. 반면 12-09(`expand250`)는 590.5MB, 12-10(`ku-bda-07` RetroMAE)은 빈 EBS에 가중치까지 넣은 438.5MB ZIP을 JupyterLab 웹 업로더(Base64 1MB 청크 PUT)로 올리려다 시간·끊김 병목이 커짐 | `runs/aws_p4a_electra_20261205_retrieved/ebs_audit_20261205.md`, `scripts/package_aws_p3_deploy.py`, `runs/retromae_aws_preflight_20261210_51J0b6/PREFLIGHT.md` |
| 3 | **Chrome 확장 끊김 + `ku-bda-autostop` + 짧은 10분 시한** | 12-09는 Chrome 확장 연결 끊김·알림 지연 중 `ku-bda-autostop`(유휴 60분 자동 중지) 발동 + 예산 소진으로 결과 회수 실패. 12-10 `ku-bda-07`은 노트북 부팅에 원래 5~7분 걸리는데 Start 후 10분 감시기 시한을 넘겨 업로드도 못 하고 중지 | `runs/expand250_dev_20261208_99kFiw/aws_events_20261209.jsonl`, `runs/retromae_aws_stage1_20261210_YNcMzp/RESULTS.md`, `scripts/run_aws_p3_ce.sh` |
| 4 | **Kaggle 자동 압축 해제와의 규칙 차이** | Kaggle Datasets CLI는 `.zip` 업로드 시 서버가 자동 압축 해제해 원격에서 `.zip` 자체 SHA-256을 잴 수 없다(내부 파일 해시만 검산 가능). 원격 ZIP 자체 SHA 검산을 지키려면 수업 AWS JupyterLab 직접 업로드 경로가 안정적으로 동작해야 함 | `runs/expand250_dev_20261208_99kFiw/RESULTS.md`, [11_gpu_options_20261218.md](11_gpu_options_20261218.md) |

---

## 3. 해결 방안 및 표준 운영 절차 (`ku-bda-07`)

### 3.1 왜 Chrome DevTools MCP (`upload_file`)가 안전한가

| 구분 | 일반 Chrome 확장(기존 실패 방식) | Chrome DevTools MCP `upload_file` (채택 방식) |
|---|---|---|
| 파일 선택 방식 | OS 네이티브 파일 선택 창(Finder) 클릭 | CDP `DOM.setFileInputFiles`로 `<input type="file">`에 경로 직접 주입 |
| 오업로드 위험 | 창이 기억한 이전 폴더 파일이 선택될 수 있음 | `filePaths`에 `runs/<실행 ID>/upload/<파일>.zip` **1개만** 명시적으로 전달 |
| 원격 ZIP 검산 | 수동 업로드 10~16분 대기 후 검산 | 자동 업로드 직후 원격 터미널에서 `sha256sum -c`로 압축 해제 전 검산 |
| 연결 안정성 | 브라우저 확장 연결 끊김 사례 있음(12-09) | 로그인된 Chrome에 CDP로 직접 연결(`list_pages` 확인 완료) |

- **다른 AI(Claude Code / Codex)에서 쓸 때:** 일반 Chrome 확장으로 Finder 창을 조작하지 말고, `chrome-devtools-mcp`(`--autoConnect` 또는 동일 CDP 연결)의 `upload_file`을 사용하거나, 이미 연결이 확인된 Antigravity 세션에서 AWS 업로드·실행을 수행한다. `upload_file`을 쓸 수 없는 환경이면 [AGENTS.md](../../AGENTS.md)에 따라 멈추고 사용자 수동 업로드에 맡긴다.

### 3.2 단계별 표준 런북

#### 단계 0. 경량 ZIP 패키징 (<50MB 목표)
1. 새 실행 폴더 `runs/<실행 ID>/upload/`를 빈 폴더로 만들고, **전송할 단일 ZIP 1개**만 생성한다.
2. **공개 사전학습 모델 가중치는 ZIP에 넣지 않는다.** `scripts/package_aws_p3_deploy.py` 방식대로 코드·설정·비공개 토큰/인덱스만 ZIP에 넣고, AWS(`us-east-1`)에서 **40자리 commit SHA 리비전 고정**으로 다운로드한 뒤 로컬에 기록한 파일 SHA-256과 대조한다. (단, [07_policy_compliance.md](07_policy_compliance.md)와 [05_models.md](05_models.md)의 모델 허용 기준을 사전에 확인한다.)
3. **자체 학습 가중치(`weights_only.pt` 등)나 공용 토큰**이 필요할 때는 `ku-bda-07` 영구 볼륨(`/home/ec2-user/SageMaker/`)에 **최초 1회만** 올려두고, 이후 실험은 작은 overlay ZIP만 전송해 재사용한다.
4. 리뷰 유래 자료(토큰 ID·학습 가중치·점수 파일 포함)는 [07_policy_compliance.md](07_policy_compliance.md)에 따라 외부 공개 호스팅·공개 GitHub·공개 데이터셋을 경유하지 않는다.
5. ZIP 포함 파일 목록과 **로컬 ZIP SHA-256**을 `archive.json`(또는 `receipt.json`)에 기록한다. 홈 폴더·다른 프로젝트 파일이 섞이지 않았는지 확인한다.

#### 단계 1. 실행 전 보고와 명시적 승인 (실행마다 필수)
- 로컬 기본 AWS CLI는 사용하지 않는다([AGENTS.md](../../AGENTS.md)).
- 수업 비용 대시보드 탭에서 `ku-bda-07`의 **현재 사용률(%)·금액·확인 시각(KST)**과 AWS 콘솔의 **대상 인스턴스(`ku-bda-07`, `us-east-1`, `ml.g6.2xlarge`)·상태(`Stopped`)**를 확인한다.
- 준비·부팅·전송·실행·회수·중지를 모두 포함한 **예상 사용 시간**을 사용자에게 보고하고, 해당 실행의 **명시적 승인**을 받은 뒤에만 시작한다.

#### 단계 2. 부팅 대기와 감시기 등록 (시한 현실화)
1. 수업 콘솔에서 `ku-bda-07` 시작을 요청하고 **시작 요청 UTC epoch**를 기록한다.
2. `Pending → InService` 부팅(보통 5~7분) 동안 60~90초 간격으로 콘솔 상태를 확인한다.
3. `InService` 확인 직후 JupyterLab을 열고 **가장 먼저** 터미널에서 원격 자동 중지 감시기(`arm_stop.sh`)를 등록한다.
   - 시한 기준은 기존 "Start 후 10분" 대신 **"Start 후 15분(또는 `InService` 확인 후 5분)"**으로 둔다. 시한 내 감시기를 등록하지 못하면 즉시 콘솔에서 중지한다.
   - [PREFLIGHT.md](../../runs/retromae_aws_preflight_20261210_51J0b6/PREFLIGHT.md) 기준 `ku-bda-07` IAM 역할의 실제 `StopNotebookInstance` 권한은 아직 실측되지 않았으므로, 첫 실행 시 권한/응답을 확인하고 **운영자 콘솔 타이머를 반드시 병행**한다.

#### 단계 3. `chrome_devtools` MCP `upload_file`로 단일 ZIP 전송
1. `list_pages`로 열린 JupyterLab 탭의 `pageId`를 확인하고, 영구 볼륨(`/home/ec2-user/SageMaker/<새_작업폴더>/`) 안으로 이동한다.
2. `take_snapshot(pageId=...)`으로 JupyterLab 상단 파일 업로드 버튼 또는 `<input type="file">` 요소의 `uid`를 확인한다.
3. `upload_file` 호출 시 아래 불변 조건을 강제한다.
   - `filePaths`는 반드시 **길이 1 배열**이며, 경로는 `<프로젝트 루트>/runs/<실행 ID>/upload/<파일>.zip`의 정확한 절대 경로여야 한다.
   - OS 파일 선택 창(Finder)이 열리거나 경로 지정이 실패하면 클릭으로 진행하지 않고 즉시 중단한 뒤 사용자에게 수동 업로드를 요청한다.

#### 단계 4. 원격 SHA-256 대조 후 압축 해제·실행
1. 업로드 완료 후 원격 Jupyter Terminal에서 **압축 해제 전에** 원격 ZIP의 SHA-256을 대조한다.
   ```sh
   printf '%s  %s\n' "<LOCAL_ZIP_SHA256>" "<ZIP_NAME>" | sha256sum -c -
   ```
2. `OK`를 확인한 뒤에만 압축을 풀고 실행한다.
3. `ku-bda-autostop`(유휴 60분 자동 중지)을 피하려면 `scripts/run_aws_p3_ce.sh` 주석대로 **열린 Jupyter Terminal 안에서 실행**하거나, 백그라운드 실행 시에도 터미널에서 60초 간격으로 진행률 로그를 출력해 유휴 판정을 막는다.

#### 단계 5. 결과 회수·검산·`Stopped` 확인
1. 원격 실행 완료 즉시 산출물을 `/home/ec2-user/SageMaker/` 영구 볼륨에 단일 `.tar`(또는 `.tar.gz`)와 `.sha256`로 묶고 `sync`한다.
2. 로컬 `runs/<실행 ID>/retrieved/`로 회수한 뒤 `shasum -a 256 -c`로 전체 아카이브 SHA-256 일치를 확인한다.
3. 원격 감시기 조기 종료 신호(`stop_now`) 또는 수업 콘솔 `Stop` 요청을 실행하고, 콘솔에서 **`Stopped` 상태**와 대시보드의 **종료 후 사용률(%)**을 확인해 실행 폴더 `RESULTS.md`에 기록한다.

---

## 4. 현재 마감 전 GPU 작업 분배 기준 (2026-12-18)

| 작업 | 권장 환경 | 이유 |
|---|---|---|
| `p3b_extra50` test 50열 채점 (`runs/p3b_x50_test_kaggle_20261218_LSryd0/`) | **Kaggle T4×2 우선 검토** (또는 AWS `ku-bda-07`) | 이미 기존 비공개 Kaggle Dataset의 DeBERTa 가중치(830MB)를 재사용해 **2.6MB만 업로드**하면 되고, 12-18 01:37 기준 Kaggle GPU가 **30.00h / 30.00h** 남아 있다(`quota.jsonl`). 단, Kaggle의 ZIP 자동 압축 해제 후 내부 파일 SHA 검산(`package.py`의 `locate_verified_input`)을 예외 허용할지 사용자가 결정해야 한다. 압축 해제 전 원격 ZIP SHA 대조를 엄격히 유지하려면 `ku-bda-07` L4를 사용한다. |
| 새 GPU 실험 (`MiniLM-L12`, `Contriever`, `DeBERTa` 선별 채점, `RetroMAE` 등 · [11](11_gpu_options_20261218.md)) | **수업 AWS `ku-bda-07` (L4 24GB, bf16)** | 12-10 기준 예산 사용률 9.1%로 여유가 크고, 본 문서의 **경량 ZIP(<50MB) + CDP `upload_file` + 원격 ZIP SHA 검산** 절차가 그대로 적용된다. |

---

## 5. 규정 대조 및 범위 확인

- 적용 조항: [AGENTS.md](../../AGENTS.md) / [CLAUDE.md](../../CLAUDE.md) (2026-12-08 결정 및 2026-12-18 보완), [01_requirements.md](01_requirements.md), [07_policy_compliance.md](07_policy_compliance.md).
- 이 문서 작성 과정에서 금지 폴더·금지 문서·백업·`04f68ae` 이전 커밋 본문·시크릿 파일에 접근하지 않았으며, AWS/Kaggle 실행·업로드를 수행하지 않았다.
- 실제 `ku-bda-07` 시작 전에는 반드시 대시보드 최신 사용률(%)과 예상 시간을 다시 보고하고 사용자 승인을 받아야 한다.
