#!/usr/bin/env bash
# Encode a 50 Hz simulation replay. Hold first and final frames for legibility.
set -euo pipefail
frames="${1:-frames}"
out="${2:-Dex5s-clip002.mp4}"
ffmpeg -nostdin -hide_banner -loglevel warning -framerate 50 -start_number 0 -i "$frames/%04d.png" \
  -vf 'tpad=start_duration=1.00:stop_duration=2.00:start_mode=clone:stop_mode=clone,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' \
  -color_primaries bt709 -colorspace bt709 -color_trc bt709 -color_range tv \
  -c:v libx264 -threads 5 -preset medium -crf 16 -movflags +faststart -an \
  -metadata title="Dex5s 转笔仿真 | 参考轨迹、固定残差和实时策略" \
  -metadata comment="Unitree Dex5s, clip_002, d0, seed 42, world 256, 50 Hz. First and last frames extended by 1 s and 2 s. Mesh source and BSD-3 license in the accompanying research archive." \
  "$out"
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,codec_name,pix_fmt,nb_frames,duration,r_frame_rate -of json "$out"

