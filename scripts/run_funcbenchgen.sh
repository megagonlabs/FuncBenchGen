#!/usr/bin/env bash
set -euo pipefail

# ---------------- Models to run ----------------
MODELS=(
  "gpt-5-2025-08-07"
)

# ---------------- I/O & experiment naming ----------------
ROOT_SAVE_DIR="./data"
EXPERIMENT_NAME="main_experiment"

# ---------------- Repro / execution knobs ----------------
NUM_TRIALS_PER_GRAPH=1
NUM_GRAPHS_PER_CONFIG=5
OVERWRITE_GRAPHS=False
VERBOSE=False

# ---------------- Graph image & aggregate files ----------------
SAVE_AGGREGATE_OUTPUTS=True # write CSV/Parquet; plots are in the notebook

# ---------------- Sweep spaces ----------------
# Core nodes to sweep (extend as needed)
CORE_NODE_OPTIONS=(
  10 
  # 20
  # 40
  )

# Pairs of [EXTRA_CONNECTED_NODES, NUM_DISCONNECTED_NODES]
# Interpretation:
#   NUM_TOTAL_NODES = CORE_NODES + NUM_DISCONNECTED_NODES + EXTRA_CONNECTED_NODES
EXTRA_DISCONNECTED_PAIRS=(
  # # no extra
  "0,0"
  # # # # # connected
  # "10,0"
  # "20,0"
  # "40,0"
  # # disconnected
  # "0,10"
  # "0,20"
  # "0,40"
  # # half & half
  # "5,5"
  # "10,10"
  # "20,20"
)

# ---------------- Type & variable naming ----------------
USE_TYPES=True
SHOW_VARNAMES_IN_DESC=False
RENAME_VARIABLES=False

# ---------------- Type subtype controls ----------------
USE_SUBTYPES=True
NUM_SUPERTYPES=5

# ---------------- GPT-5 controls (defaults 'medium') ----------------
GPT5_THINKING_BUDGET="medium"  # minimal | low | medium | high
GPT5_VERBOSITY="medium"        # low | medium | high

# ---------------- Noise inputs ----------------
NUM_NOISE_INPUTS=0

# ---------------- Launcher ----------------
SCRIPT_DIR="./src"
PYTHON_BIN="python"

for MODEL in "${MODELS[@]}"; do
  echo "[run] model=${MODEL}"

  for CORE_NODES in "${CORE_NODE_OPTIONS[@]}"; do
    # Derive MCP range from CORE_NODES
    MCP_START=1
    MCP_STOP=$(( CORE_NODES - 1 ))

    # MCP_STEP = CORE_NODES // 10
    if (( CORE_NODES >= 10 )); then
      MCP_STEP=$(( CORE_NODES / 10 ))
    else
      MCP_STEP=1
    fi

    # Skip invalid MCP range (e.g., CORE_NODES < 2)
    if (( MCP_STOP < MCP_START )); then
      echo "[skip] core_nodes=${CORE_NODES} -> invalid MCP range (${MCP_START}..${MCP_STOP})"
      continue
    fi

    for PAIR in "${EXTRA_DISCONNECTED_PAIRS[@]}"; do
      # Parse "EXTRA_CONNECTED,DISCONNECTED"
      IFS=',' read -r EXTRA_CONNECTED_NODES NUM_DISCONNECTED_NODES <<< "${PAIR}"

      # Compute total nodes from the rule:
      # extra connected nodes = NUM_TOTAL_NODES - (CORE_NODES + NUM_DISCONNECTED_NODES)
      NUM_TOTAL_NODES=$(( CORE_NODES + NUM_DISCONNECTED_NODES + EXTRA_CONNECTED_NODES ))

      # Sanity check
      if (( NUM_TOTAL_NODES < CORE_NODES )); then
        echo "[skip] total nodes < core nodes (should not happen) core=${CORE_NODES} total=${NUM_TOTAL_NODES}"
        continue
      fi

      echo "[run] core=${CORE_NODES} mcp=[${MCP_START}:${MCP_STOP}:${MCP_STEP}] extra_connected=${EXTRA_CONNECTED_NODES} disconnected=${NUM_DISCONNECTED_NODES} total=${NUM_TOTAL_NODES}"

      "${PYTHON_BIN}" "${SCRIPT_DIR}/funcbenchgen.py" run \
        --model "${MODEL}" \
        --root_save_dir "${ROOT_SAVE_DIR}" \
        --experiment_name "${EXPERIMENT_NAME}" \
        --num_graphs_per_config "${NUM_GRAPHS_PER_CONFIG}" \
        --save_aggregate_outputs "${SAVE_AGGREGATE_OUTPUTS}" \
        --num_trials_per_graph "${NUM_TRIALS_PER_GRAPH}" \
        --use_types "${USE_TYPES}" \
        --verbose "${VERBOSE}" \
        --mcp_start "${MCP_START}" \
        --mcp_stop "${MCP_STOP}" \
        --mcp_step "${MCP_STEP}" \
        --num_total_nodes "${NUM_TOTAL_NODES}" \
        --core_nodes "${CORE_NODES}" \
        --num_disconnected_nodes "${NUM_DISCONNECTED_NODES}" \
        --show_variable_names_in_description "${SHOW_VARNAMES_IN_DESC}" \
        --rename_variables "${RENAME_VARIABLES}" \
        --use_subtypes "${USE_SUBTYPES}" \
        --num_supertypes "${NUM_SUPERTYPES}" \
        --thinking_budget "${GPT5_THINKING_BUDGET}" \
        --verbosity "${GPT5_VERBOSITY}" \
        --num_noise_inputs "${NUM_NOISE_INPUTS}" \
        --overwrite_graphs "${OVERWRITE_GRAPHS}" \
        --on_wrong_inputs "Execute" \
        --overwrite_results False
    done
  done
done