#!/bin/sh
# docker/dpkg-metadata.sh ROOT FILE... -- emit minimal distro-aware dpkg metadata and
# /etc/os-release for the Ubuntu packages copied into the FROM scratch runtime image.
#
# FILE... are the build-stage source paths of every file copied into ROOT from outside
# /opt/radiance (the same paths passed to docker/licenses.sh). FFmpeg and ROCm files are
# skipped; every other file must belong to an installed Ubuntu package.
set -eu

R=$1
shift

W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT

owner() {   # owner PATH -- the package that installed PATH, under any name usrmerge gives it
  for p in "$1" "$(readlink -f "$1")"; do
    for q in "$p" "/usr$p" "${p#/usr}"; do
      o=$(dpkg-query -S "$q" 2>/dev/null | grep -v "^diversion " | head -1) || continue
      [ -n "$o" ] && { echo "${o%%:*}"; return 0; }
    done
  done
  return 1
}

record_path() {
  pkg=$1
  dst=$2
  if [ -e "$R$dst" ] || [ -L "$R$dst" ]; then
    echo "$dst" >> "$W/files.$pkg"
  fi
}

: > "$W/pkgs"
for f in "$@"; do
  rp=$(readlink -f "$f" 2>/dev/null || echo "$f")
  case "$f:$rp" in
    /opt/ffmpeg/*|*/opt/ffmpeg/*|/opt/rocm/*|*/_rocm_sdk_*/*|*:/opt/rocm/*|*:*/_rocm_sdk_*/*)
      continue
      ;;
  esac
  p=$(owner "$f") || { echo "dpkg-metadata.sh: no package owns $f" >&2; exit 1; }
  echo "$p" >> "$W/pkgs"

  base=$(basename "$f")
  case "$f" in
    */ld-linux-x86-64.so.2)
      record_path "$p" "/lib64/ld-linux-x86-64.so.2"
      ;;
    *.so|*.so.*)
      record_path "$p" "/usr/lib/x86_64-linux-gnu/$base"
      ;;
    /bin/busybox)
      record_path "$p" "/usr/bin/busybox"
      record_path "$p" "/bin/sh"
      ;;
    /usr/bin/curl)
      record_path "$p" "/usr/bin/curl"
      ;;
    /usr/bin/jq)
      record_path "$p" "/usr/bin/jq"
      ;;
    /usr/share/ca-certificates/mozilla)
      record_path "$p" "/etc/ssl/certs/ca-certificates.crt"
      ;;
    *)
      record_path "$p" "$f"
      ;;
  esac
done

mkdir -p "$R/etc" "$R/var/lib/dpkg/info"
cp -L /etc/os-release "$R/etc/os-release"

: > "$R/var/lib/dpkg/status"
for p in $(sort -u "$W/pkgs"); do
  dpkg-query -s "$p" >> "$R/var/lib/dpkg/status"
  printf '\n' >> "$R/var/lib/dpkg/status"

  arch=$(dpkg-query -W -f='${Architecture}' "$p")
  ma=$(dpkg-query -W -f='${Multi-Arch}' "$p")
  if [ "$ma" = "same" ]; then
    info_name="${p}:${arch}"
  else
    info_name="$p"
  fi

  if [ -f "$R/usr/share/doc/$p/copyright" ]; then
    echo "/usr/share/doc/$p/copyright" >> "$W/files.$p"
  fi

  list_file="$R/var/lib/dpkg/info/${info_name}.list"
  md5_file="$R/var/lib/dpkg/info/${info_name}.md5sums"
  : > "$list_file"
  : > "$md5_file"

  if [ -f "$W/files.$p" ]; then
    sort -u "$W/files.$p" > "$W/sorted.$p"
    cp "$W/sorted.$p" "$list_file"
    while IFS= read -r dst; do
      if [ -f "$R$dst" ] && [ ! -L "$R$dst" ]; then
        sum=$(md5sum "$R$dst" | awk '{print $1}')
        printf '%s  %s\n' "$sum" "${dst#/}" >> "$md5_file"
      fi
    done < "$W/sorted.$p"
  fi
done
