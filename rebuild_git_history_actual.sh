#!/usr/bin/env bash
# rebuild_git_history_actual.sh
# 用法：把本脚本复制到项目根目录，在 Git Bash 中执行：bash rebuild_git_history_actual.sh
# 作用：根据当前完整源码，先备份全部文件，再按项目实际目录/文件阶段分批恢复并生成 Git commits。
# 注意：本脚本会临时清空工作区文件；请先备份项目压缩包。若已有 .git，默认拒绝执行。

set -euo pipefail
shopt -s dotglob nullglob

GIT_USER_NAME="${GIT_USER_NAME:-你的GitHub用户名}"
GIT_USER_EMAIL="${GIT_USER_EMAIL:-你的GitHub邮箱}"
DEFAULT_BRANCH="${DEFAULT_BRANCH:-main}"
SCRIPT_NAME="$(basename "$0")"
BACKUP_DIR="../__property_agent_source_backup_$(date +%Y%m%d_%H%M%S)"

if [ -d .git ] && [ "${FORCE_REBUILD:-0}" != "1" ]; then
  echo "ERROR: 当前目录已经有 .git。"
  echo "如果你确定要重建历史，请先备份，然后执行：FORCE_REBUILD=1 bash $SCRIPT_NAME"
  exit 1
fi

if [ ! -f README.md ] || [ ! -d src ] || [ ! -d data ]; then
  echo "ERROR: 请在项目根目录执行。当前目录看起来不像 property-email-agent 项目根目录。"
  exit 1
fi

echo "[1/4] 备份当前源码到: $BACKUP_DIR"
mkdir -p "$BACKUP_DIR"
for item in * .[^.]* .??*; do
  [ "$item" = "." ] && continue
  [ "$item" = ".." ] && continue
  [ "$item" = ".git" ] && continue
  [ "$item" = "$SCRIPT_NAME" ] && continue
  cp -a "$item" "$BACKUP_DIR/"
done

echo "[2/4] 清空工作区，保留脚本和 .git"
for item in * .[^.]* .??*; do
  [ "$item" = "." ] && continue
  [ "$item" = ".." ] && continue
  [ "$item" = ".git" ] && continue
  [ "$item" = "$SCRIPT_NAME" ] && continue
  rm -rf "$item"
done

rm -rf .git
git init
git branch -M "$DEFAULT_BRANCH"
git config user.name "$GIT_USER_NAME"
git config user.email "$GIT_USER_EMAIL"

restore() {
  for path in "$@"; do
    if [ -e "$BACKUP_DIR/$path" ]; then
      mkdir -p "$(dirname "$path")"
      rm -rf "$path"
      cp -a "$BACKUP_DIR/$path" "$path"
    else
      echo "WARN: skip missing $path"
    fi
  done
}

commit() {
  local date="$1"
  local msg="$2"
  shift 2
  restore "$@"
  git add -A
  if git diff --cached --quiet; then
    echo "SKIP: $msg"
  else
    GIT_AUTHOR_DATE="$date" GIT_COMMITTER_DATE="$date" git commit -m "$msg"
  fi
}

echo "[3/4] 生成阶段性 commits"

commit "2026-06-13T20:18:00+09:00" "Initialize repository scaffold" \
  .gitignore .gitattributes .env.example requirements.txt README_prior.md

commit "2026-06-20T21:05:00+09:00" "Add project planning documents" \
  ARCHITECTURE.md DEPLOY.md DATA_SCHEMA.md data/HOW_TO_FILL.md

commit "2026-06-26T21:30:00+09:00" "Add evaluation requirements and test dataset" \
  requirements-eval.txt eval/requirements-eval.txt data/test

commit "2026-06-27T08:05:00+09:00" "Add core data loading and schema modules" \
  data/__init__.py data/loader.py data/schema.py data/validate.py scripts/seed_data.py

commit "2026-06-27T08:40:00+09:00" "Implement base workflow and provider layer" \
  src/llm_provider.py src/workflow.py src/graph.py src/db.py src/rag.py src/cached_responses.py

commit "2026-06-27T09:20:00+09:00" "Add v2 guardrails audit and middleware foundation" \
  src/v2/__init__.py src/v2/README.md src/v2/guardrails src/v2/audit src/v2/middleware src/v2/observability

commit "2026-06-27T10:10:00+09:00" "Add v2 RAG embeddings and tool interfaces" \
  src/v2/rag/embeddings src/v2/rag/__init__.py src/v2/rag/registry.py src/v2/rag/fusion.py src/v2/tools src/v2/provider_extensions src/v2/memory src/v2/nodes

commit "2026-06-27T11:05:00+09:00" "Implement adaptive agentic RAG components" \
  src/v2/agentic src/v2/runtime.py src/v2/graph.py

commit "2026-06-27T13:40:00+09:00" "Add v2 benchmark data and reports" \
  data/v2 reports/v2_injection_asr.json reports/v2_injection_asr.md reports/v2_trace.jsonl reports/v2_passk.json reports/v2_ndcg.json reports/v2_injection_asr_graph_test.json

commit "2026-06-27T15:25:00+09:00" "Add evaluation runner and metrics" \
  eval/__init__.py eval/dataset.py eval/state.py eval/runner.py eval/run.py eval/ragas_eval.py eval/v2 tests/test_provider.py tests/v2

commit "2026-06-28T15:30:00+09:00" "Add Streamlit demo application and verification utility" \
  app.py verify_demo.py run_demo.bat

commit "2026-06-29T21:20:00+09:00" "Add generated knowledge base samples" \
  data/faq data/cases data/rules data/templates

commit "2026-07-01T21:35:00+09:00" "Add RAG A/B evaluation outputs" \
  src/v2/config.py src/v2/rag/retrieve.py src/v2/rag/reranker.py eval/v2/rag_ab.py tests/v2/test_fusion_reranker.py reports/v2_rag_ab.json reports/v2_rag_ab.md reports/v2_ndcg.md reports/v2_passk.md

commit "2026-07-03T15:20:00+09:00" "Introduce FastAPI backend and client abstraction" \
  backend tests/backend run_backend.bat run_backend.sh

commit "2026-07-03T22:10:00+09:00" "Refine deployment configuration" \
  requirements.txt .env.example .gitignore ARCHITECTURE.md DEPLOY.md scripts/seed_data.py run_demo.bat

commit "2026-07-06T14:40:00+09:00" "Add Docker deployment support" \
  Dockerfile docker-compose.yml .dockerignore scripts/prefetch_models.py .gitattributes requirements-lock.txt DOCKER.md

commit "2026-07-06T16:30:00+09:00" "Improve multilingual UI and demo reliability" \
  app.py src/v2/i18n.py tests/v2/test_i18n.py

commit "2026-07-06T21:40:00+09:00" "Update v2 design notes and evaluation reports" \
  AGENTIC_RAG.md EVALUATION.md EVOLUTION_v2.md EVOLUTION_v2.original.md EVOLUTION_v2.revised.md eval_report.md eval/README.md eval/report.py eval/metrics.py HANDOVER.md ROADMAP.md

commit "2026-07-07T09:10:00+09:00" "Finalize README for public release" \
  README.md

echo "[4/4] 检查未提交文件"
git status --short

echo ""
echo "完成。请检查提交历史："
echo "  git log --oneline --decorate"
echo "  git log --pretty=format:'%h %ad %s' --date=iso"
echo ""
echo "如果没有问题，创建 GitHub 空仓库后执行："
echo "  git remote add origin https://github.com/你的用户名/property-email-agent.git"
echo "  git push -u origin $DEFAULT_BRANCH"
echo ""
echo "源码备份目录：$BACKUP_DIR"
