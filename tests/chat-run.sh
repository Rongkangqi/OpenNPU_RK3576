#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
export A1_PROOF=1
unset A1_Q_SINGLE A1_W4_NARROW A1_CHAT_REPLAY
sha256sum a1-open q4.bin qwen.bpe conversation.txt
for task in cache replay; do
    echo BEGIN "$task"
    if [ "$task" = replay ]; then export A1_CHAT_REPLAY=1; fi
    ./a1-open probe
    ./a1-open chat q4.bin qwen.bpe 8 <conversation.txt
    ./a1-open probe
    echo END
done
echo CHAT_PASS
