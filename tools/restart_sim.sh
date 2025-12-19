#!/usr/bin/env bash
set -euo pipefail

# ===== 設定 =====
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
WORLD="$HOME/codex/install/psycho_nav/share/psycho_nav/worlds/tourist_square.world"

echo "[1/5] stop all related processes"
# launch を握ってる親プロセスを落とす（残骸対策）
pkill -f "ros2 launch" || true
pkill -f "nav2_" || true
pkill -f "slam_toolbox" || true
pkill -f "robot_state_publisher" || true
pkill -f "spawn_entity.py" || true
pkill -f "topic_tools" || true
pkill -f "gzclient" || true
pkill -f "gzserver" || true

sleep 1

echo "[2/5] cleanup gazebo locks/logs"
rm -f ~/.gazebo/gazebo.master.lock 2>/dev/null || true
rm -rf ~/.gazebo/log/* 2>/dev/null || true

echo "[3/5] restart ros2 daemon (graph refresh)"
ros2 daemon stop 2>/dev/null || true
sleep 1
ros2 daemon start 2>/dev/null || true

echo "[4/5] start gzserver (gazebo_ros launch)"
# これが唯一の gzserver になる
nohup ros2 launch gazebo_ros gzserver.launch.py world:="$WORLD" verbose:=true \
  > /tmp/gzserver.log 2>&1 &

sleep 2

echo "[5/5] check /clock"
if ros2 topic echo --once /clock >/dev/null 2>&1; then
  echo "clock OK"
else
  echo "NO clock (see /tmp/gzserver.log)"
  exit 1
fi

echo "done."
echo "log: /tmp/gzserver.log"
