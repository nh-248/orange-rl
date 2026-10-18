"""Watch the running evaluation for arm oscillation at rest and Gazebo contacts.
Writes events to osc_events.log: OSC (arm holding still per the controller reference but the
actual joints moving > 5 mrad peak-to-peak over 0.5 s) and CONTACT (Gazebo collision pairs
involving the robot), each tagged with the evaluation's current arm and tree."""
import os, sys, time, re, csv, subprocess, threading, collections
import numpy as np, rclpy
from rclpy.node import Node
from control_msgs.msg import JointTrajectoryControllerState
OUT = sys.argv[1]; DUR = float(sys.argv[2])
HCSV = os.path.expanduser('~/agri_ws/experiment_results/eval_v3/health_per_tree.csv')
lock = threading.Lock()
def where():
    try:
        rows = list(csv.DictReader(open(HCSV)))
        r = rows[-1]; nxt = int(r['seed']) + 1
        return (r['arm'], nxt) if nxt <= 9029 else ('next arm', 9000)
    except Exception:
        return ('?', 0)
def log(msg):
    with lock, open(OUT, 'a') as fh:
        fh.write(time.strftime('%H:%M:%S ') + msg + '\n')
# contacts thread
def contacts():
    p = subprocess.Popen(['gz', 'topic', '-e', '/gazebo/default/physics/contacts', '-u'],
                         stdout=subprocess.PIPE, text=True, bufsize=1)
    pairs = collections.Counter(); last = time.time()
    for line in p.stdout:
        for m in re.finditer(r'collision1: "([^"]+)" collision2: "([^"]+)"', line):
            a, b = m.group(1), m.group(2)
            if 'ur' in a.lower() or 'ur' in b.lower() or 'link' in a or 'link' in b:
                pairs[tuple(sorted((a, b)))] += 1
        if time.time() - last > 2.0:
            if pairs:
                arm, tree = where()
                log(f'CONTACT {arm} tree {tree}: ' + '; '.join(f'{a} <-> {b} x{n}' for (a, b), n in pairs.most_common(4)))
            pairs.clear(); last = time.time()
threading.Thread(target=contacts, daemon=True).start()
rclpy.init(); node = Node('osc_probe')
buf = collections.deque(maxlen=250)   # ~0.5 s at 500 Hz
state = dict(last=0.0)
def cb(m):
    ref = np.array(m.reference.positions or m.desired.positions)
    act = np.array(m.feedback.positions or m.actual.positions)
    rv = m.reference.velocities or m.desired.velocities
    vel = float(np.abs(np.array(rv)).max()) if len(rv) else 0.0
    buf.append((time.time(), vel, act, ref))
    if len(buf) == buf.maxlen and time.time() - state['last'] > 2.0:
        vels = [b[1] for b in buf]
        if max(vels) < 1e-4:                               # reference holding still
            A = np.array([b[2] for b in buf]); ptp = A.max(0) - A.min(0)
            err = np.abs(buf[-1][3] - buf[-1][2])
            if ptp.max() > 0.005:
                arm, tree = where()
                names = list(m.joint_names)
                log(f'OSC {arm} tree {tree}: peak-to-peak ' + ', '.join(f'{n.replace("_joint","")} {1000*v:.0f}mrad' for n, v in zip(names, ptp) if v > 0.002)
                    + ' | offset from reference ' + ', '.join(f'{n.replace("_joint","")} {1000*e:.0f}' for n, e in zip(names, err) if e > 0.005))
                state['last'] = time.time()
node.create_subscription(JointTrajectoryControllerState, '/joint_trajectory_controller/controller_state', cb, 50)
log(f'monitor started (duration {DUR:.0f} s)')
t0 = time.time()
while time.time() - t0 < DUR:
    rclpy.spin_once(node, timeout_sec=0.1)
log('monitor finished')
