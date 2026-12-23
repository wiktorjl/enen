#!/bin/sh
set -eu

# Each command uses private fixtures, including a tiny configuration so that
# tuning all sixteen recipes is fast and never touches the real model or data.
project_dir=$(pwd)
binary_dir=${ENEN_TEST_BIN_DIR:-"$project_dir/build"}
fixture_dir=$(mktemp -d "${TMPDIR:-/tmp}/enen-cli-test.XXXXXX")
trap 'rm -rf "$fixture_dir"' EXIT HUP INT TERM

fail() {
    echo "FAIL: $*" >&2
    if [ -f "$fixture_dir/command.log" ]; then
        cat "$fixture_dir/command.log" >&2
    fi
    exit 1
}

expect_failure() {
    if "$@" > "$fixture_dir/command.log" 2>&1; then
        fail "command should fail: $*"
    fi
}

head -n 1 datasets/optdigits.tra > "$fixture_dir/original.tra"
cp "$fixture_dir/original.tra" "$fixture_dir/raw.tra"
converter="$binary_dir/convert_optdigits"

expect_failure "$converter" "$fixture_dir/raw.tra" "$fixture_dir/./raw.tra"
cmp "$fixture_dir/original.tra" "$fixture_dir/raw.tra"
ln -s raw.tra "$fixture_dir/alias.tra"
expect_failure "$converter" "$fixture_dir/raw.tra" "$fixture_dir/alias.tra"
cmp "$fixture_dir/original.tra" "$fixture_dir/raw.tra"
ln "$fixture_dir/raw.tra" "$fixture_dir/hardlink.tra"
expect_failure "$converter" "$fixture_dir/raw.tra" "$fixture_dir/hardlink.tra"
cmp "$fixture_dir/original.tra" "$fixture_dir/hardlink.tra"

echo 'earlier valid output' > "$fixture_dir/previous.csv"
cp "$fixture_dir/previous.csv" "$fixture_dir/output.csv"
echo 'malformed input' > "$fixture_dir/invalid.tra"
expect_failure "$converter" "$fixture_dir/invalid.tra" "$fixture_dir/output.csv"
cmp "$fixture_dir/previous.csv" "$fixture_dir/output.csv"
mkdir "$fixture_dir/destination"
expect_failure "$converter" "$fixture_dir/raw.tra" "$fixture_dir/destination"
[ -d "$fixture_dir/destination" ] || fail 'failed rename removed the destination'
for leftover in "$fixture_dir"/*.tmp.*; do
    [ ! -e "$leftover" ] || fail 'failed conversion left a temporary file'
done

cd "$fixture_dir"
mkdir conf models
cat > conf/digits.conf <<'EOF'
input_size=2
hidden_layers=3
output_size=2
learning_rate=0.05
epochs=1
train_dataset=train.csv
test_dataset=test.csv
EOF
cat > train.csv <<'EOF'
0,0,0
1,1,1
0,0.5,0
1,0.5,1
0.1,0.2,0
0.9,0.8,1
EOF
cat > test.csv <<'EOF'
0.3,0.1,0
0.7,0.9,1
EOF
cat > validation.csv <<'EOF'
0.2,0.3,0
0.8,0.7,1
EOF

"$binary_dir/digits" > command.log 2>&1
expect_failure "$binary_dir/inr" --load models/digits.model

check_image_demo() {
    model=$1
    shift
    "$binary_dir/inr" "$@" > command.log 2>&1
    grep -q '^1024 pixels / 59 parameters' command.log || fail 'unexpected image budget'
    [ "$(wc -c < "$model")" -lt 1024 ] || fail 'model exceeds raw image size'
    awk '
        /^Epoch / { checkpoints++; if ($2 == 0) initial = $4; final = $4 }
        END { exit !(checkpoints == 4 && final > 0 && final < initial / 5) }
    ' command.log || fail 'image reconstruction did not improve'

    # The saved parameters alone must reproduce every row of the last checkpoint.
    awk '/^Epoch 3000 / { rows = 32; next } rows > 0 { print; rows-- }' command.log > expected.txt
    "$binary_dir/inr" --load "$model" > decoded.txt
    [ "$(wc -l < decoded.txt)" -eq 33 ] || fail 'expected one decoded image'
    sed '1d' decoded.txt | cmp expected.txt - || fail 'decoded image changed after loading'
}

check_image_demo models/heart.model
check_image_demo models/heart-positional-missing.model --positional --missing
grep -q 'Training on 717 pixels, holding out 307' command.log || fail 'incorrect image split'
awk '
    /^Epoch 0 / { initial = $7 }
    /^Epoch 3000 / { final = $7 }
    END { exit !(final > 0 && final < initial / 5) }
' command.log || fail 'held-out error did not improve'

expect_failure "$binary_dir/gym" --load models/digits.model
grep -q -- '--load requires --validation' command.log || fail 'missing validation guard'
cp train.csv copied-training.csv
expect_failure "$binary_dir/gym" --load models/digits.model --validation copied-training.csv
grep -q 'overlap' command.log || fail 'copied training rows were not rejected'
cp test.csv copied-test.csv
expect_failure "$binary_dir/gym" --load models/digits.model --validation copied-test.csv
grep -q 'overlap' command.log || fail 'copied test rows were not rejected'

"$binary_dir/gym" --load models/digits.model --validation validation.csv > command.log 2>&1
grep -q 'Fitting 6 samples; validating on 2 samples.' command.log || fail 'independent validation failed'
"$binary_dir/gym" > command.log 2>&1
grep -q 'Fitting 4 samples; validating on 2 samples.' command.log || fail 'default holdout failed'

# Image compression: a 4x4 gradient through compress and decompress.
printf 'P2\n# gradient\n4 4\n255\n0 17 34 51 68 85 102 119 136 153 170 187 204 221 238 255\n' > in.pgm
"$binary_dir/inr" compress in.pgm tiny.model --hidden 3,3 --frequencies 0 --epochs 20 > command.log 2>&1
grep -q 'Saved tiny.model' command.log || fail 'compress did not save a model'
"$binary_dir/inr" decompress tiny.model out.pgm --size 8 > command.log 2>&1
[ "$(head -n 2 out.pgm | tail -n 1)" = '8 8' ] || fail 'decompressed size is wrong'
[ "$(wc -c < out.pgm)" -eq 75 ] || fail 'decompressed file length is wrong'
"$binary_dir/inr" compress out.pgm tiny.model --epochs 1 > command.log 2>&1 || fail 'binary PGM rejected'

printf 'P2 3 2 255 0 0 0 0 0 0' > wide.pgm
expect_failure "$binary_dir/inr" compress wide.pgm bad.model
printf 'P5 4 4 255\nabc' > short.pgm
expect_failure "$binary_dir/inr" compress short.pgm bad.model
printf 'P2 100 100 255 0' > large.pgm
expect_failure "$binary_dir/inr" compress large.pgm bad.model
expect_failure "$binary_dir/inr" compress in.pgm bad.model --bits 17
expect_failure "$binary_dir/inr" compress in.pgm bad.model --hidden 99,3
expect_failure "$binary_dir/inr" compress in.pgm bad.model --epochs
expect_failure "$binary_dir/inr" decompress in.pgm bad.pgm
expect_failure "$binary_dir/inr" decompress tiny.model bad.pgm --size 1
[ ! -e bad.model ] && [ ! -e bad.pgm ] || fail 'a rejected command wrote a file'

# Lossless compression: every pixel returns, and no existing file is replaced.
gate="$binary_dir/enen_gate"
printf 'P5\n4 4\n255\nabcdefghijklmnop' > plain.pgm
printf 'P5 # comment\n4 4 255 abcdefghijklmnop' > commented.pgm
"$gate" compress commented.pgm small.enl > command.log 2>&1 || fail 'lossless compression failed'
"$gate" decompress small.enl restored.pgm > command.log 2>&1 || fail 'lossless decompression failed'
cmp plain.pgm restored.pgm || fail 'lossless compression changed the image'
"$gate" probe plain.pgm probed.enl > command.log 2>&1 || fail 'probe failed'
cmp small.enl probed.enl || fail 'probe and compress wrote different files'
"$gate" encode in.pgm text.enl > command.log 2>&1 || fail 'text PGM rejected'
"$gate" decode text.enl text.pgm > command.log 2>&1 || fail 'text PGM not restored'
[ "$(tail -c 16 text.pgm | od -An -tu1 | tr -s ' \n' ' ')" = \
    ' 0 17 34 51 68 85 102 119 136 153 170 187 204 221 238 255 ' ] || fail 'text PGM changed'

printf 'P2\n2 2\n255\n1 2 3 4\n# the end\n' > remark.pgm
"$gate" compress remark.pgm remark.enl > command.log 2>&1 || fail 'a comment after the pixels was rejected'
printf 'P2\n2 2\n255\n1 2 3 4\n# the end\n5\n' > remark-more.pgm
expect_failure "$gate" compress remark-more.pgm bad.enl
grep -q 'more data follows' command.log || fail 'data after a comment was not explained'
[ "$(ls -l small.enl | cut -c 1-10)" = "$(ls -l plain.pgm | cut -c 1-10)" ] ||
    fail 'a compressed file has unusual permissions'

expect_failure "$gate" compress in.pgm small.enl
cmp small.enl probed.enl || fail 'an existing compressed file was replaced'
expect_failure "$gate" decompress text.enl restored.pgm
cmp plain.pgm restored.pgm || fail 'an existing image was replaced'

for image in wide.pgm short.pgm large.pgm small.enl missing.pgm; do
    expect_failure "$gate" compress "$image" bad.enl
done
printf 'P2 2 2 15 0 5 10 15' > dim.pgm
expect_failure "$gate" compress dim.pgm bad.enl
grep -q 'must be 255' command.log || fail 'a smaller maximum sample was not explained'
{ cat plain.pgm; printf 'x'; } > trailing.pgm
expect_failure "$gate" compress trailing.pgm bad.enl
grep -q 'more data follows' command.log || fail 'data after the image was not explained'
head -c $(($(wc -c < small.enl) - 1)) small.enl > cut.enl
for file in cut.enl plain.pgm missing.enl; do
    expect_failure "$gate" decompress "$file" bad.pgm
done
expect_failure "$gate" compress plain.pgm
(trap '' XFSZ; ulimit -f 0; "$gate" compress plain.pgm bad.enl) > /dev/null 2>&1 &&
    fail 'a failed write was not reported'
[ ! -e bad.enl ] && [ ! -e bad.pgm ] || fail 'a rejected lossless command wrote a file'
for leftover in *.enl.tmp.* *.pgm.tmp.*; do
    [ ! -e "$leftover" ] || fail 'a failed write left a temporary file'
done

# This time the signal kills the program halfway. The name must stay free. With
# "|| exit", the inner shell reports the signal, where the message is discarded.
(ulimit -c 0; ulimit -f 0; "$gate" compress plain.pgm killed.enl || exit 1) > /dev/null 2>&1 &&
    fail 'an interrupted write was not reported'
[ ! -e killed.enl ] || fail 'an interrupted write left an incomplete file'
"$gate" compress plain.pgm killed.enl > command.log 2>&1 || fail 'an interrupted write blocks the next'
cmp small.enl killed.enl || fail 'the file differs after an interrupted write'

# The one benchmark image where a network pays for its own nine bytes.
"$gate" bench 42 circle > command.log 2>&1 || fail 'benchmark failed'
grep -q 'Conventional.*Network.*Hybrid' command.log || fail 'the benchmark columns have no titles'
awk '$1 == "circle" && $2 == 1735 && $3 == 1827 && $4 == 1733 && $5 == "Hybrid" { found = 1 }
    END { exit !found }' command.log || fail 'the circle no longer gives the documented sizes'
"$gate" draw circle circle.pgm 42 > command.log 2>&1 || fail 'drawing an image failed'
"$gate" compress circle.pgm circle.enl > command.log 2>&1 || fail 'drawn image rejected'
grep -q 'mode 8 (Hybrid)' command.log || fail 'the drawn circle differs from the benchmark'
"$gate" decompress circle.enl circle-restored.pgm > command.log 2>&1 || fail 'hybrid file rejected'
cmp circle.pgm circle-restored.pgm || fail 'the hybrid mode changed the image'
expect_failure "$gate" draw circle circle.pgm
expect_failure "$gate" bench 0
expect_failure "$gate" bench 42 triangle

echo 'All CLI safety and validation tests passed.'
