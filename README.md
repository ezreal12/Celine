# Celine

프로젝트 셀린: 사용자의 개발 요청 또는 오류 로그를 바탕으로 소스 코드를 분석하고, 계획 수립·코드 생성·수정을 수행하는 LLM 기반 개발 어시스턴트입니다.

Last updated: 2026-12-20

## 주요 기능

- **요청 모드 / 오류 디버깅 모드**: 실행 시 모드를 선택합니다.
  - `1`: 사용자 요청을 입력받아 요구사항으로 분해
  - `2`: `./error_log.txt`의 오류 스택을 읽어 오류 항목으로 분해
- **LangGraph 워크플로우**: `main.py`의 `StateGraph`가 다음 순서로 동작합니다.
  `analyze_user_requests` → `read_file` → `input_master` → `code_listup` → `create_new_code` → `update_code` → `fix_code` → `print_state`
- **프로젝트 문서화 및 RAG 검색**: 대상 소스 파일을 LLM으로 요약한 문서를 `./docs`에 pickle로 캐시하고, `rag_module.py`의 BM25 + Chroma 앙상블 retriever로 관련 문서를 검색합니다.
- **계획 검토 루프**: 마스터 에이전트가 작성한 개발 계획을 번역해 보여주고, 사용자가 `pass`를 입력할 때까지 피드백을 반영해 재계획합니다.
- **코드 생성/수정/검증 단계**: 계획을 기준으로 새 파일과 수정 대상 파일을 분류한 뒤, 각 에이전트가 코드를 작성·수정하고 `fix_code` 단계에서 다시 점검합니다.

## 실행 방법

1. 저장소의 `env_example`을 참고해 `.env`를 작성합니다.
   - `BASE_URL`: Ollama 서버 주소 (예: `http://localhost:11434`)
   - `PROJECT_PATH`: 작업 대상 프로젝트의 루트 경로
   - `IGNORE_LIST`: 소스 파일 수집 시 제외할 패턴 목록 (`[]` 형식)
2. Ollama 서버를 준비합니다. `main.py`는 다음 모델을 사용합니다.
   - `gemma2:27b-instruct-q6_K` (고수준 에이전트)
   - `gemma2:2b` (요청/로그 분석 등 저수준 에이전트)
   - `snowflake-arctic-embed2:latest` (임베딩)
3. 실행합니다.

```bash
python main.py
```

실행 후 모드(`1` 또는 `2`)를 입력하고, 요청 모드에서는 명령어를, 오류 디버깅 모드에서는 미리 준비한 `./error_log.txt`를 사용합니다. 계획 출력 뒤에는 피드백을 입력하며, 진행하려면 `pass`를 입력합니다.

## 저장소 구조

| 경로 | 설명 |
|---|---|
| `main.py` | LangGraph 워크플로우 정의, 모델 초기화, 진입점 |
| `master_agent_module.py` | 요청 분해, 오류 로그 분석, 마스터/재계획/오류 수정 에이전트 체인 |
| `code_read_agent.py` | 소스 파일 요약(문서화) 및 문서 압축 체인 |
| `code_listup_agent.py` | 계획 기반 대상 파일 목록 추출 |
| `new_code_agent.py` | 신규 파일 코드 생성 |
| `code_update_agent.py` | 기존 파일 코드 수정 |
| `code_fix_agent.py` | 생성/수정 코드 점검 및 보정 |
| `translator_agent_module.py` | 계획 출력 번역 |
| `rag_module.py` | BM25 + Chroma 앙상블 retriever 구성 |
| `file_util.py` | 파일 읽기/쓰기, docs 캐시 저장·로드, 파일 분류 유틸 |
| `str_util.py`, `log_util.py` | 문자열 처리 및 `./logs/log.txt` 로깅 |
| `test_files/` | RAG 및 파일 읽기 관련 테스트 스크립트 |
| `memo/` | 개발 메모 텍스트 파일 |

## 요구사항 및 주의사항

- `Pipfile`은 `python_version = "3.12"` 및 `lark` 패키지를 선언합니다. 소스 코드는 추가로 `langchain`, `langchain_community`, `langchain_core`, `langgraph`, `python-dotenv`, `typing_extensions`, `Chroma`, `BM25Retriever` 등을 import하므로 실행 환경에 해당 패키지가 필요합니다.
- `.env` 파일은 커밋하지 않습니다(`.gitignore`에 포함).
- 실행 중 `./docs`(문서 캐시)와 `./logs/log.txt`가 생성되며, 모두 `.gitignore`에 포함되어 있습니다.
- `PROJECT_PATH` 대상 프로젝트의 소스 파일을 읽고, `update_code`/`create_new_code`/`fix_code` 단계에서 해당 파일을 실제로 덮어씁니다. 실행 전 대상 프로젝트를 백업하거나 버전 관리 상태에서 사용하세요.
- 오류 디버깅 모드는 현재 디렉터리의 `./error_log.txt`를 읽으므로 실행 전에 해당 파일을 준비해야 합니다.
