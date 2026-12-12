#!/usr/bin/env bash
# Run from the authorized EM12 result directory. Inputs remain read-only.
set -euo pipefail
root=$PWD
test -f env.sh
case "$1" in
  biddy|branch|iep) task=$1 ;;
  *) echo "Choose biddy, branch, or iep"; exit 2 ;;
esac
dest=$(mktemp -d "$root/replicate-$task.XXXXXXXX")
echo "$dest"
mkdir "$dest/evidence" "$dest/incoming" "$dest/studies"
cp sources.py env.sh "$dest"
check_result() {
    local stamp="$root/evidence/$1"_artifacts.sha256
    sha256sum -c --quiet "$stamp"
    printf '%s %s\n' "$1" "$(wc -l <"$stamp")"
}
if test "$task" = branch; then
    cp BRANCH_ANGLE.md branch_{angle,score,verify}.py placement_{fit,model,forecast,law,score}.py "$dest"
    cp evidence/{position_inputs.json,branch_budget.json,angle_vote.sha256,angle_score_final.sha256} "$dest/evidence/"
    ln -s "$root/studies/position_input" "$dest/studies/position_input"
    cd "$dest"
    source env.sh
    "$P" -B branch_angle.py smoke
    sha256sum -c --quiet evidence/angle_vote.sha256 evidence/angle_score_final.sha256
    "$P" -B placement_fit.py main boundary
    "$P" -B placement_forecast.py blind main boundary
    "$P" -B branch_angle.py train main
    "$P" -B branch_angle.py train boundary
    "$P" -B branch_angle.py blind
    "$P" -B branch_score.py
    "$P" -B branch_verify.py
    check_result branchtest
    check_result branchsecond
    exit 0
fi
cp biddy_{geometry,input,joint,links,packets,roles,state}.py direction_{baselines,fit,predict,score,summary,verify,specific,readout}.py "$dest"
cp DIRECTION.md DIRECTION_CHECKS.md CUT_VALUE.md READOUT.md cut_value.py readout_contrast.py "$dest"
cp evidence/direction_vote.sha256 "$dest/evidence/"
if test "$task" = biddy; then
    ln -s "$root/incoming/biddy.h5ad" "$dest/incoming/biddy.h5ad"
else
    test -f "$root/evidence/iep_libraries.json"
    cp iep_{files,packets}.py "$dest"
    ln -s "$root/incoming/iep" "$dest/incoming/iep"
fi
cd "$dest"
source env.sh
if test "$task" = biddy; then
    "$P" -B biddy_roles.py
    "$P" -B biddy_input.py --extra-days
    "$P" -B biddy_links.py
    "$P" -B biddy_packets.py
    folds=(0 1 2 3 4)
else
    "$P" -B iep_files.py table
    "$P" -B iep_files.py rna
    "$P" -B iep_packets.py
    folds=(0 1)
fi
"$P" -B biddy_joint.py
"$P" -B biddy_geometry.py
export PYTHONPATH=$PWD
V="$D/latentcellworld_validation_20261130/mirror/venv/bin/python"
"$V" -B biddy_state.py
"$V" -B direction_baselines.py
"$V" -B direction_fit.py smoke
sha256sum -c --quiet evidence/direction_vote.sha256
if test "$task" = biddy; then
    check_result bidata
else
    check_result iepdata
fi
"$V" -B direction_fit.py "$task" "${folds[@]}"
"$V" -B direction_predict.py "$task" blind
"$V" -B direction_predict.py "$task" seen
"$V" -B direction_score.py "$task"
"$V" -B direction_verify.py "$task"
"$V" -B direction_summary.py "$task"
check_result "$task"check
"$V" -B direction_specific.py "$task"
check_result "$task"specific
"$V" -B cut_value.py "$task"
check_result "$task"cut
"$V" -B direction_readout.py "$task"
check_result "$task"reader
"$V" -B readout_contrast.py "$task"
check_result "$task"heads
