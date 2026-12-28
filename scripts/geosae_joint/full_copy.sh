# copy_train_shards <source folder> <own folder on local disk>: fills <own folder>/train. Sourced by full_train.sh.
# If another job of ours already has a complete copy on this disk, links to it instead (a hard link stays valid when that job deletes its own).
copy_train_shards() {
    local from=$1 to=$2 other start=$SECONDS
    # Another copy in progress on this node: wait for it, at most 30 minutes, since the disk can't hold two.
    for other in /tmp/sarun_osv5m_full_*; do
        [ "$other" = "$to" ] && continue
        for _ in $(seq 60); do
            [ -e "$other/copying" ] && [ ! -e "$other/complete" ] || break
            echo "waiting for the copy in $other"; sleep 30
        done
        if [ -e "$other/complete" ] && ln -f "$other"/train/*.tar "$to/train/" && [ "$(ls "$to/train" | wc -l)" = 490 ]; then
            echo "linked to $other"; touch "$to/complete"; return 0
        fi
    done
    touch "$to/copying"
    local total used
    read -r total used < <(df --output=size,used -BG /tmp | tail -1 | tr -d G)
    # Leave other people room: at most 65% of the disk in use, everything included.
    if [ $((used + 307)) -gt $((total * 65 / 100)) ]; then echo "not enough room on $(hostname): $used of $total GB used"; return 1; fi
    (cd "$from" && ls *.tar) | xargs -P 6 -I{} dd if="$from/{}" of="$to/train/{}" bs=16M status=none
    [ "$(stat -c %s "$to"/train/*.tar | awk '{s += $1} END {printf "%.0f", s}')" = "$(cd "$from" && stat -c %s *.tar | awk '{s += $1} END {printf "%.0f", s}')" ] || { echo "copy is incomplete"; return 1; }
    touch "$to/complete"
    echo "copied to $(hostname) in $((SECONDS - start)) s"
}
