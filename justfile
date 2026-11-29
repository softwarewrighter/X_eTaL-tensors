# X_eTaL-tensors tasks. Recipes call scripts/*.sh, which hold the
# logic and work without just too. `just` alone lists the recipes.

set positional-arguments

# List the recipes
default:
    @just --list

# Get and build xetal at the known-good commit (XETAL_COMMIT): work/xetal, bin/xetal
xetal:
    scripts/xetal.sh

# Get X_eTaL-libraries at LIBRARIES_COMMIT (work/libraries); prints the library directories used here
libraries:
    scripts/libraries.sh

# The known-good X_eTaL: XETAL_COMMIT and the binary's version
xetal-version: xetal
    @cat XETAL_COMMIT
    @bin/xetal --version | head -1

# Check the known-good X_eTaL: the CLI builds, answers and imports a standard library
check-xetal:
    scripts/check-xetal.sh

# Evaluate an expression with the known-good xetal, every library on XETAL_PATH: just eval "tn:r_ank 2 3 r_eshape 0"
eval expr:
    @scripts/xt eval --ascii -e "$1"

# The directories to put on XETAL_PATH: export XETAL_PATH="$(just path)"
path:
    @scripts/xt path

# The libraries: name, recommended alias, what it is
libs:
    @scripts/libs.py table | column -t -s "$(printf '\t')"

# Start a library from templates/Library: just new-lib Tensor tn: "tensors as arrays"
new-lib name alias summary:
    scripts/new-lib.sh "$1" "$2" "$3"

# Run a library's test programs (or one): just run Tensor basics
run name prog="":
    @scripts/run-lib.sh "$1" ${2:+"$2"}

# Run a library's demos (or one): just demo Tensor scalar-to-tensor
demo name prog="":
    @scripts/run-lib.sh --demos "$1" ${2:+"$2"}

# A demo or test as a notebook, each statement then its output: just show Tensor scalar-to-tensor
show name prog="":
    @scripts/run-lib.sh --echo --demos "$1" ${2:+"$2"}

# The exported names and their types: just types Tensor
types name:
    @scripts/xt type "libs/$1/src/$1.xtl"

# Test every library with reg-rs: pinned types, test programs, demos
test:
    scripts/test-libs.sh

# Test one library: just test-lib Tensor
test-lib name:
    scripts/test-libs.sh "$1"

# Create missing baselines and accept new output for one library (review the diff!)
bless name:
    XETAL_BLESS=1 scripts/test-libs.sh "$1"

# American spellings only: every tracked file we own, British forms flagged
spelling:
    @scripts/check-spelling.py

# The gate: pinned X_eTaL and libraries, tooling self-tests, every baseline, spelling, CHANGES, markdown
gate:
    scripts/gate.sh

# Show the agentrail saga state and the current step
status:
    agentrail status
