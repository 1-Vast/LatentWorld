set -eu
source env.sh
sha256sum family_tasks.py conditional.py fit_conditional.py check_conditional.py PROTOCOL_G.md evidence/schedule-card.md >evidence/family_code.sha256
"$P" check_conditional.py
if [ ! -d family_cache ]; then "$P" -u family_tasks.py; fi
"$P" -u fit_conditional.py --smoke
"$P" -u fit_conditional.py
test "$(find families -name '*.pt' | wc -l)" -eq 126
sha256sum families/*.pt >evidence/family_weights.sha256
echo ok >log/g.done
