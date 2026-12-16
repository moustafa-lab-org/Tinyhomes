#!/usr/bin/env bash
# Set up asmgate on macOS (Apple Silicon or Intel), Linux, or Windows Subsystem for Linux.
#
#   ./install.sh                 create the conda environment, install asmgate, write the config
#   ./install.sh --pull-model    also download the recommended model with Ollama
#   ./install.sh --with-atb      also install the AllTheBacteria command-line tool
#   ./install.sh --docker        run Shovill / Prokka / mlst from containers instead of conda
#   ./install.sh --conda conda   build the environment with this program (conda, mamba, micromamba or a path)
#   ./install.sh --dry-run       print what would be done and change nothing
#
# Other options: --env NAME (default asmgate), --model NAME, --with-miniforge, --no-doctor.
# Safe to run again: existing environments and config files are kept.
set -euo pipefail

ENV_NAME="asmgate"
MODEL=""
DRY_RUN=0
PULL_MODEL=0
WITH_ATB=0
WITH_MINIFORGE=0
USE_DOCKER=0
CONDA_CHOICE=""
RUN_DOCTOR=1
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASMGATE_HOME_DIR="${ASMGATE_HOME:-$HOME/asmgate-work}"

while [ $# -gt 0 ]; do
    case "$1" in
        --env) ENV_NAME="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --pull-model) PULL_MODEL=1; shift ;;
        --with-atb) WITH_ATB=1; shift ;;
        --with-miniforge) WITH_MINIFORGE=1; shift ;;
        --docker) USE_DOCKER=1; shift ;;
        --conda) CONDA_CHOICE="${2:?--conda needs a program name, for example: --conda conda}"; shift 2 ;;
        --no-doctor) RUN_DOCTOR=0; shift ;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
done

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
note() { printf '    %s\n' "$*"; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
run()  {
    if [ "$DRY_RUN" -eq 1 ]; then printf '    [dry run] %s\n' "$*"; else "$@"; fi
}

# ASMGATE_FAKE_OS / ASMGATE_FAKE_ARCH let --dry-run show what another platform would do.
OS="${ASMGATE_FAKE_OS:-$(uname -s)}"
ARCH="${ASMGATE_FAKE_ARCH:-$(uname -m)}"
WSL=0
if [ "$OS" = "Linux" ] && grep -qi microsoft /proc/version 2>/dev/null; then WSL=1; fi
case "$OS" in
    Darwin|Linux) ;;
    *) die "Unsupported system: $OS. On Windows, run this inside WSL (Ubuntu)." ;;
esac

if [ "$OS" = "Darwin" ]; then
    MEM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 17179869184) / 1073741824 ))
else
    MEM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 16777216) / 1048576 ))
fi
if [ -z "$MODEL" ]; then
    if [ "$MEM_GB" -lt 12 ]; then MODEL="qwen3.5:4b"; else MODEL="qwen3.5:9b"; fi
fi
PLATFORM_NOTE="$OS $ARCH"
[ "$WSL" -eq 1 ] && PLATFORM_NOTE="$PLATFORM_NOTE (Windows Subsystem for Linux)"
say "System: $PLATFORM_NOTE, about ${MEM_GB} GB memory. Model: $MODEL"
if [ "$WSL" -eq 1 ]; then
    note "Keep reads and outputs inside the Linux file system (e.g. ~/data), not under /mnt/c: it is much faster."
fi

# ---------------------------------------------------------------------------------------------
# 1. conda
# ---------------------------------------------------------------------------------------------
CONDA=""
if [ -n "$CONDA_CHOICE" ]; then
    if command -v "$CONDA_CHOICE" >/dev/null 2>&1; then
        CONDA="$CONDA_CHOICE"
    elif [ "$DRY_RUN" -eq 1 ]; then
        CONDA="$CONDA_CHOICE"
        note "('$CONDA_CHOICE' was not found on this machine; showing the commands anyway)"
    else
        die "'$CONDA_CHOICE' (given with --conda) was not found. Give a program on your PATH, or its full path."
    fi
else
    # conda first: it accepts every value people have in their conda settings. mamba stops on some
    # of them (ssl_verify set to 'truststore' or to a path starting with ~).
    for candidate in conda mamba micromamba; do
        if command -v "$candidate" >/dev/null 2>&1; then CONDA="$candidate"; break; fi
    done
fi
if [ -z "$CONDA" ] && [ "$WITH_MINIFORGE" -eq 1 ]; then
    say "Installing Miniforge into ~/miniforge3"
    INSTALLER="Miniforge3-$(uname)-$(uname -m).sh"
    run curl -fsSL -o "/tmp/$INSTALLER" "https://github.com/conda-forge/miniforge/releases/latest/download/$INSTALLER"
    run bash "/tmp/$INSTALLER" -b -p "$HOME/miniforge3"
    CONDA="$HOME/miniforge3/bin/conda"
    [ "$DRY_RUN" -eq 1 ] || [ -x "$CONDA" ] || CONDA="$HOME/miniforge3/bin/mamba"
fi
if [ -z "$CONDA" ] && [ "$DRY_RUN" -eq 1 ]; then
    CONDA="conda"
    note "(no conda found on this machine; showing the commands anyway)"
fi
if [ -z "$CONDA" ]; then
    die "No conda, mamba or micromamba found. Install Miniforge (https://conda-forge.org/download/) or rerun with --with-miniforge."
fi
say "Using $CONDA"

# Apple Silicon: Prokka's tbl2asn helper has no native arm64 build on bioconda, so the
# environment is created for Intel (osx-64) and runs under Rosetta 2.
SUBDIR=""
if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ] && [ "$USE_DOCKER" -eq 0 ]; then
    SUBDIR="osx-64"
    if [ "$DRY_RUN" -eq 0 ] && ! arch -x86_64 /usr/bin/true >/dev/null 2>&1; then
        die "Rosetta 2 is needed for the bioinformatics tools. Install it with: softwareupdate --install-rosetta --agree-to-license"
    fi
    note "Apple Silicon: the tools environment is built for Intel (osx-64) and runs under Rosetta 2."
fi

env_prefix() {
    "$CONDA" env list 2>/dev/null | awk -v name="$ENV_NAME" '$1 == name && !seen {print $NF; seen = 1}'
}

# What to try when the environment could not be created.
create_failed_help() {
    echo
    case "$(basename "$CONDA")" in
        mamba|micromamba)
            note "If the message was 'ssl_verify does not contain a valid file path': mamba cannot use the"
            note "ssl_verify value in your conda settings. It needs the full path of a certificate file that"
            note "exists; it rejects a path starting with ~ and the word 'truststore'."
            note "See the value with:  conda config --show ssl_verify"
            if command -v conda >/dev/null 2>&1; then
                note "conda accepts 'truststore', so this may be all that is needed:  ./install.sh --conda conda"
            fi
            ;;
        *)
            note "If it was a certificate (SSL) error, check the setting with:  conda config --show ssl_verify"
            ;;
    esac
    note "If the packages could not be solved, the tools can run from containers instead:  ./install.sh --docker"
}

PREFIX="$(env_prefix || true)"
if [ -n "$PREFIX" ] && [ -d "$PREFIX" ]; then
    say "Environment '$ENV_NAME' already exists at $PREFIX (keeping it)"
else
    if [ "$USE_DOCKER" -eq 1 ]; then
        PACKAGES=(python=3.11 pip)
        say "Creating environment '$ENV_NAME' (Python only; the tools will run from containers)"
    else
        PACKAGES=(python=3.11 pip "shovill>=1.1" "prokka>=1.14.6" "mlst>=2.23")
        say "Creating environment '$ENV_NAME' with Shovill, Prokka and mlst (this can take several minutes)"
    fi
    # --override-channels: use conda-forge and bioconda only, whatever channels the user's own
    # settings add. Anaconda's 'defaults' channel has its own terms of service and slows the solve.
    CREATE=("$CONDA" create -y -n "$ENV_NAME" --override-channels -c conda-forge -c bioconda "${PACKAGES[@]}")
    if [ -n "$SUBDIR" ]; then CREATE=(env CONDA_SUBDIR="$SUBDIR" "${CREATE[@]}"); fi
    if ! run "${CREATE[@]}"; then
        create_failed_help
        die "The environment was not created. The messages above come from $(basename "$CONDA")."
    fi
    PREFIX="$(env_prefix || true)"
    if [ "$DRY_RUN" -eq 1 ] && [ -z "$PREFIX" ]; then PREFIX="<conda envs>/$ENV_NAME"; fi
    [ -n "$PREFIX" ] || die "The environment was not created. Read the messages above; if conda could not solve it, try: ./install.sh --docker"
    if [ -n "$SUBDIR" ] && [ "$DRY_RUN" -eq 0 ]; then
        # keep later installs into this environment on the same architecture
        printf 'subdir: %s\n' "$SUBDIR" >> "$PREFIX/.condarc"
    fi
fi

# ---------------------------------------------------------------------------------------------
# 2. asmgate itself, and Prokka's databases
# ---------------------------------------------------------------------------------------------
say "Installing asmgate into the environment"
# --prefer-binary: for each dependency, take the newest version that has a ready-made build for this
# Python. Some packages have stopped publishing Intel-Mac builds (cryptography after 48.0.1), and on
# Apple Silicon this environment is an Intel one. Without the option pip tries to compile them, which
# needs a Rust toolchain.
if ! run "$PREFIX/bin/python" -m pip install --quiet --prefer-binary -e "$REPO_DIR"; then
    echo
    note "pip could not install asmgate's Python dependencies (see its messages above)."
    note "If it was a certificate (SSL) error, give pip your organisation's certificate file and run"
    note "this installer again:  export PIP_CERT=/full/path/to/ca.pem"
    die "asmgate was not installed. The environment '$ENV_NAME' itself is fine and will be reused."
fi

if [ "$USE_DOCKER" -eq 0 ] && [ "$DRY_RUN" -eq 0 ]; then
    # Prokka is a Perl script: it needs the environment's own perl first on PATH. The output is
    # captured first, because under 'pipefail' a grep -q that stops reading early looks like a failure.
    PROKKA_DBS="$(PATH="$PREFIX/bin:$PATH" "$PREFIX/bin/prokka" --listdb 2>&1 || true)"
    if ! grep -q 'Kingdoms:.*[A-Za-z]$' <<<"$PROKKA_DBS"; then
        say "Indexing Prokka's databases (once)"
        PATH="$PREFIX/bin:$PATH" "$PREFIX/bin/prokka" --setupdb >/dev/null 2>&1 || note "prokka --setupdb reported a problem; 'asmgate doctor' will show it."
    fi
fi

# ---------------------------------------------------------------------------------------------
# 3. config file
# ---------------------------------------------------------------------------------------------
CONFIG="$ASMGATE_HOME_DIR/config.toml"
if [ -f "$CONFIG" ]; then
    say "Config $CONFIG already exists (keeping it)"
else
    say "Writing $CONFIG"
    if [ "$DRY_RUN" -eq 0 ]; then
        mkdir -p "$ASMGATE_HOME_DIR"
        {
            echo "# Written by install.sh. Run 'asmgate config show' to see every setting and its default."
            echo "[tools]"
            if [ "$USE_DOCKER" -eq 1 ]; then
                echo 'runner = "docker"'
            else
                echo "env_prefix = [\"$PREFIX\"]"
            fi
            echo
            echo "[llm]"
            echo "model = \"$MODEL\""
        } > "$CONFIG"
    fi
fi

# ---------------------------------------------------------------------------------------------
# 4. AllTheBacteria CLI and the model server
# ---------------------------------------------------------------------------------------------
ATB_URL="https://raw.githubusercontent.com/allthebacteria/atb-cli/main/install.sh"
if [ -x "$PREFIX/bin/atb" ]; then
    say "AllTheBacteria CLI found: $PREFIX/bin/atb"
elif command -v atb >/dev/null 2>&1; then
    say "AllTheBacteria CLI found: $(command -v atb)"
elif [ "$WITH_ATB" -eq 1 ]; then
    # Into the environment, so asmgate finds it and it is on PATH whenever the environment is active.
    say "Installing the AllTheBacteria CLI (atb) into $PREFIX/bin"
    if [ "$DRY_RUN" -eq 1 ]; then
        note "[dry run] curl -fsSL $ATB_URL | ATB_INSTALL_DIR=$PREFIX/bin bash"
    else
        # System programs first: on a Mac, /usr/bin/curl trusts the certificates in the system
        # keychain, which the curl inside the conda environment does not. The environment's bin
        # directory goes last, so that the atb installer finds its target on PATH and does not add a
        # line to the shell start-up files.
        atb_install() {
            (export PATH="/usr/bin:/bin:$PATH:$PREFIX/bin" ATB_INSTALL_DIR="$PREFIX/bin"
             curl -fsSL "$ATB_URL" | bash)
        }
        # The atb installer asks GitHub for the latest version; that lookup is rate-limited per
        # network address and can be refused on a shared one. If so, try once more with a known version.
        if atb_install || { [ -z "${ATB_VERSION:-}" ] && note "Trying again with atb v0.22.1 ..." && ATB_VERSION="v0.22.1" atb_install; }; then
            note "Then download its tables once (about 2 GB):  $PREFIX/bin/atb fetch"
        else
            note "The atb download did not finish (see above). Everything else works without it, but"
            note "species profiles cannot be built. To try again:  ./install.sh --with-atb"
        fi
    fi
else
    say "AllTheBacteria CLI (atb) not found. It is needed to build species profiles."
    note "Install it with:  ./install.sh --with-atb"
    note "Then:             atb fetch        (about 2 GB, once)"
fi

if command -v ollama >/dev/null 2>&1; then
    say "Ollama found: $(command -v ollama)"
    if [ "$PULL_MODEL" -eq 1 ]; then
        say "Downloading $MODEL (several GB)"
        if ! run ollama pull "$MODEL"; then
            note "The model was not downloaded. If Ollama is not running, open the Ollama app"
            note "(or run 'ollama serve' in another terminal), then:  ollama pull $MODEL"
        fi
    else
        note "Fetch the model when ready:  ollama pull $MODEL"
    fi
else
    say "Ollama not found. It runs the local model."
    if [ "$OS" = "Darwin" ]; then
        note "Install: download the app from https://ollama.com/download (or: brew install ollama)"
    else
        note "Install: curl -fsSL https://ollama.com/install.sh | sh"
        [ "$WSL" -eq 1 ] && note "On WSL you can instead run Ollama on Windows and set [llm] base_url to reach it."
    fi
    note "Then:    ollama pull $MODEL"
fi
if [ "$MEM_GB" -ge 32 ]; then
    note "This machine has room for a larger model: set [llm] model = \"qwen3.5:27b\" to try it."
fi

# ---------------------------------------------------------------------------------------------
# 5. check
# ---------------------------------------------------------------------------------------------
if [ "$RUN_DOCTOR" -eq 1 ] && [ "$DRY_RUN" -eq 0 ]; then
    say "Checking the installation"
    ASMGATE_HOME="$ASMGATE_HOME_DIR" "$PREFIX/bin/asmgate" doctor --no-model-probe || true
fi

say "Done."
note "Commands live in $PREFIX/bin: activate with '$( basename "$CONDA" ) activate $ENV_NAME' or call them by full path."
note "MCP server command for other clients: $PREFIX/bin/asmgate-mcp"
note "Next:  atb fetch   (once, about 2 GB), then build species profiles, for example:"
note "       asmgate profile build \"Staphylococcus aureus\" \"Escherichia coli\""
