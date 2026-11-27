#!/usr/bin/env bash
# source scripts/tools/replay/set_replay_env.sh <profile> [output_root]

_set_replay_env() {
  local script_file="$1" sourced="$2" profile="${3:-}" custom_root="${4:-}"
  local repo_root replay_root dataset_kind force_mode source_kind=libero
  local current_source="${HDF5_TRAJ_SOURCE_DIR:-}"

  case "$profile" in
    -h|--help|help)
      cat <<'EOF'
用法：source scripts/tools/replay/set_replay_env.sh <profile> [output_root]

可选 profile：
  realworld
  tabero_gentle        tabero_firm
  tabero_force_gentle  tabero_force_firm
  tabero_binary       tabero_binary_gentle  tabero_binary_firm

output_root 可指定已有的输出根目录。HDF5_TRAJ_SOURCE_DIR 可指定自定义输入目录。
EOF
      return 0
      ;;
  esac

  if [[ "$sourced" != 1 ]]; then
    echo "请用 source scripts/tools/replay/set_replay_env.sh <profile>" >&2
    return 2
  fi

  repo_root="$(cd "$(dirname "$script_file")/../../.." && pwd)" || return
  local datasets="$repo_root/benchmarks/datasets"

  case "$profile" in
    realworld)           dataset_kind="replay/replay_$(date +%Y%m%d_%H%M%S)"; force_mode=; source_kind=realworld ;;
    tabero_gentle)       dataset_kind=tabero;        force_mode=gentle_force ;;
    tabero_firm)         dataset_kind=tabero;        force_mode=firm_force ;;
    tabero_force_gentle) dataset_kind=tabero_force;  force_mode=gentle_force ;;
    tabero_force_firm)   dataset_kind=tabero_force;  force_mode=firm_force ;;
    tabero_binary)       dataset_kind=tabero_binary; force_mode= ;;
    tabero_binary_gentle) dataset_kind=tabero_binary; force_mode=gentle_force ;;
    tabero_binary_firm)   dataset_kind=tabero_binary; force_mode=firm_force ;;
    *)
      echo "未知或缺少 profile：$profile。请用 --help 查看可选值。" >&2
      return 2
      ;;
  esac

  replay_root="$datasets/$dataset_kind${force_mode:+/$force_mode}"
  if [[ -n "$custom_root" ]]; then
    replay_root="$(cd "$custom_root" 2>/dev/null && pwd)" || {
      echo "输出根目录不存在：$custom_root" >&2
      return 2
    }
  fi

  case "${current_source%/}" in
    ""|"$datasets/libero/assembled_hdf5"|"$datasets/realworld/assembled_hdf5")
      current_source="$datasets/$source_kind/assembled_hdf5"
      ;;
  esac
  export HDF5_TRAJ_SOURCE_DIR="$current_source"
  export OUTPUT_REPLAYED_DEMOS_DIR="$replay_root/replayed_demos/"
  export OUTPUT_REPLAYED_VIDEOS_DIR="$replay_root/video_datasets/"
  export REPLAYED_DEMOS_DIR="$OUTPUT_REPLAYED_DEMOS_DIR"
  export USE_TABERO_TASKS="${USE_TABERO_TASKS:-0}"
  if [[ "$source_kind" == realworld ]]; then
    export OUTPUT_REPLAYED_FORCE_PLOTS_DIR="$replay_root/force_plot_datasets/"
  fi

  printf '[set_replay_env] %s\n  HDF5_TRAJ_SOURCE_DIR=%s\n  OUTPUT_REPLAYED_DEMOS_DIR=%s\n  OUTPUT_REPLAYED_VIDEOS_DIR=%s\n' \
    "$profile" "$HDF5_TRAJ_SOURCE_DIR" "$OUTPUT_REPLAYED_DEMOS_DIR" "$OUTPUT_REPLAYED_VIDEOS_DIR"
}

if [[ -n "${ZSH_VERSION:-}" ]]; then
  if [[ "$ZSH_EVAL_CONTEXT" == *:file ]]; then
    _set_replay_env "${(%):-%x}" 1 "$@"
  else
    _set_replay_env "${(%):-%x}" 0 "$@"
  fi
elif [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  _set_replay_env "${BASH_SOURCE[0]}" 1 "$@"
else
  _set_replay_env "${BASH_SOURCE[0]}" 0 "$@"
fi
