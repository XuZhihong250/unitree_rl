#!/usr/bin/env bash
# Launch from Bash. WSL can use the existing Isaac Sim installation via interop.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export H1_LAUNCHER='bash ./run.sh'

if command -v wslpath >/dev/null && [[ -n ${WSL_DISTRO_NAME:-} || -n ${WSL_INTEROP:-} ]]; then
    py=${H1_PYTHON:-/mnt/d/Anaconda/envs/env_isaaclab/python.exe}
    if [[ $py == *.exe ]]; then
        if [[ ! -f $py ]]; then
            echo "Missing Isaac Lab Python: $py. Set H1_PYTHON to its Linux path." >&2
            exit 1
        fi
        sim=${ISAAC_PATH:-/mnt/c/isaacsim}
        if [[ ! -d $sim/kit ]]; then
            echo "Missing Isaac Sim: $sim. Set ISAAC_PATH to its Linux path." >&2
            exit 1
        fi
        win=$(wslpath -w "$root")
        ISAAC_PATH=$(wslpath -w "$sim")
        export ISAAC_PATH CARB_APP_PATH="$ISAAC_PATH\kit" EXP_PATH="$ISAAC_PATH\apps"
        # Do not mix Linux Python packages with the Windows Python process.
        export PYTHONPATH="$win;$win\.deps;$ISAAC_PATH\site"
        export WSLENV="ISAAC_PATH/w:CARB_APP_PATH/w:EXP_PATH/w:PYTHONPATH/w:H1_LAUNCHER/w${WSLENV:+:$WSLENV}"
        # Relative paths already resolve from the caller's working directory.
        # Convert absolute paths, including each model passed after --compare.
        args=()
        for arg in "$@"; do
            case "$arg" in
                /*) arg=$(wslpath -w "$arg") ;;
                --checkpoint=/*|--low_checkpoint=/*|--robot_usd=/*|--snapshot=/*|--compare=/*|--run=/*)
                    arg="${arg%%=*}=$(wslpath -w "${arg#*=}")" ;;
            esac
            args+=("$arg")
        done
        exec "$py" -u "$win\main.py" "${args[@]}"
    fi
elif command -v cygpath >/dev/null; then
    # Retain compatibility with existing Git Bash sessions.
    py=$(cygpath -u "${H1_PYTHON:-D:/Anaconda/envs/env_isaaclab/python.exe}")
    win=$(cygpath -aw "$root")
    ISAAC_PATH=$(cygpath -aw "${ISAAC_PATH:-$root/../IsaacLab/_isaac_sim}")
    export ISAAC_PATH CARB_APP_PATH="$ISAAC_PATH\kit" EXP_PATH="$ISAAC_PATH\apps"
    export PYTHONPATH="$win;$win\.deps;$ISAAC_PATH\site${PYTHONPATH:+;$PYTHONPATH}"
    export MSYS2_ARG_CONV_EXCL="${MSYS2_ARG_CONV_EXCL:+$MSYS2_ARG_CONV_EXCL;}--kit_args="
    exec "$py" -u "$win\main.py" "$@"
fi

# A native Linux Isaac Lab Python can be selected explicitly in WSL.
export PYTHONPATH="$root:$root/.deps-linux${PYTHONPATH:+:$PYTHONPATH}"
exec "${H1_PYTHON:-python3}" -u "$root/main.py" "$@"
