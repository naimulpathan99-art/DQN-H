"""DQN-H • Guided practice | UTF-8 | Python 3.10+ | python -m pip install numpy
Run python DQN_H_Skeleton.py to see progress. Start with --task 1 --hint.
Edit only the 13 TODO blocks, replacing the entire raise line with your work.
Each task has independent tests. No archive or internet is required after NumPy.
Use --task 4 to check a single change. Run --demo after all tasks pass.
The tasks cover the equation lab. Full training and simulation are in the ZIP.
"""
from pathlib import Path
import argparse
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
C, DT, BUF, TAU, EPS = 10., .05, .1, .8, 1e-12


def dimensions(k):
    """(1–2) Return hosts, switches, directed fabric links."""
    if k < 2 or k % 2:
        raise ValueError("Use a positive even pod count")
    return k**3//4, 5*k**2//4, k**3


def admission(load, paths, demand, capacity=C):
    """(3–7) Each row of paths contains the link IDs of one candidate."""
    residual = capacity - np.asarray(load, float)
    # TODO 01 | Eq. 06–07 | Find the bottleneck
    # প্রতি path-এর link ID দিয়ে residual নিন। একেকটি row-র সবচেয়ে ছোট মানটি demand-এর সঙ্গে তুলনা করুন।
    # Return (headroom, valid). Both arrays have one entry per path.
    raise NotImplementedError("Task 01")


def commit(load, paths, valid, index, demand):
    """(8–9) Reserve one route. A blocked request leaves the state untouched."""
    x = np.zeros(len(paths), int)
    after = np.array(load, float)
    if not np.any(valid):
        return x, after
    if index is None or not (0 <= index < len(paths)) or not valid[index]:
        raise ValueError("Choose exactly one feasible path")
    x[index] = 1
    after[paths[index]] += demand
    return x, after


def offer(demand, xi, remaining, dt=DT):
    """(10) Input arrays are aligned by flow."""
    # TODO 02 | Eq. 10 | Cap the rate
    # এক ধাপে বাকি data-র বেশি পাঠানো যায় না। Gbit-কে seconds দিয়ে ভাগ করুন।
    # Return one offered rate per flow as a NumPy array.
    raise NotImplementedError("Task 02")


def utilization(A, capacity=C, threshold=TAU):
    """(12–15) Return u, peak, mean, population SD and congested fraction."""
    u = np.minimum(1., A / capacity)
    # TODO 03 | Eq. 12–15 | Count busy links
    # আগে utilization ১-এ থামান। অব্যবহৃত link-ও গড়ের মধ্যে থাকবে।
    # Return (u, peak, mean, sd, clr). The last four values are scalars.
    raise NotImplementedError("Task 03")


def service(rates, src, dst, incidence, A, remaining):
    """(16–20) incidence[i,e] is 1 if flow i uses directed link e."""
    outbound = np.bincount(src, weights=rates)
    inbound = np.bincount(dst, weights=rates)
    per_link = np.minimum(1., C / (A + EPS))
    host = np.minimum(1., C / (np.maximum(outbound[src], inbound[dst]) + EPS))
    # TODO 04 | Eq. 18–20 | Share capacity
    # প্রতি flow-এর source ও destination খুঁজুন। পথে নেই এমন link যেন minimum না কমায়।
    # Define bottleneck, beta, goodput and left. Keep the existing return line.
    raise NotImplementedError("Task 04")
    return per_link, outbound, inbound, host, beta, goodput, left


def backlog(q, A, incidence):
    """(21–23) All delay outputs are in seconds. Empty steps contribute zero."""
    tentative = q + DT * (A - C)
    # TODO 05 | Eq. 21–23 | Track a virtual queue
    # আগে সীমাহীন backlog বের করুন। overflow হিসাব করার আগে সেটি রেখে দিন।
    # Return (after, overflow, delays, mean_delay_s). The first two arrays index links.
    raise NotImplementedError("Task 05")


def power(A, q, u, endpoints, k):
    """(24–27) endpoints[e] contains the switch IDs on a directed link."""
    _, N, _ = dimensions(k)
    degree = np.bincount(endpoints.ravel(), minlength=N)
    def incident(values):
        return np.bincount(endpoints.ravel(), weights=np.repeat(values, 2), minlength=N)
    y = (A > 0) | (q > 0)
    z = (np.arange(N) < k*k//2) | (incident(y) > 0)
    rho = np.minimum(1., incident(A / C) / degree)
    # TODO 06 | Eq. 25–27 | Account for power
    # Switch-এর জন্য capped u ব্যবহার করবেন না। প্রতিটি incident link-এর A/C নিন।
    # Return (y, z, rho, link_watts, switch_watts, total_watts).
    raise NotImplementedError("Task 06")


def energy(watts, dt=DT):
    """(28) Integrate equal-duration steps."""
    return np.sum(watts) * dt / 1000.


def dominates(a, b):
    """(29–30) Inputs are time-averaged cost vectors with total energy first."""
    return bool(np.all(a <= b) and np.any(a < b))


def masked_choice(values, valid):
    """(31) Return Python index or None if admission is impossible."""
    # TODO 07 | Eq. 31 | Mask illegal actions
    # কোনো বৈধ পথ না থাকলে None দিন। অবৈধ Q-এর জায়গায় খুব ছোট মান রাখুন।
    # Return a Python int or None. Use the original array index.
    raise NotImplementedError("Task 07")


def horizon(rate, gamma=.95):
    """(32) Approximate time scale, not a cutoff."""
    return 1 / (rate*(1-gamma))


def calls(requests, seconds=60, interval=3):
    """(33) Standalone flow decisions and periodic profile decisions."""
    return requests, math.ceil(seconds / interval)


def network(x, weights):
    """(34–37) Forward pass through the two hidden layers and dueling heads."""
    W, b, U, d, Wa, ba, Wv, bv = weights
    h1 = np.maximum(0., W @ x + b)
    # TODO 08 | Eq. 35–37 | Evaluate the network
    # দুইটি layer-এর প্রতিটির পর negative মান শূন্য করুন। একই hidden output দুই head-এ দিন।
    # Define h2, adv, value (scalar) and Q. Keep the existing return line.
    raise NotImplementedError("Task 08")
    return h1, h2, adv, value, Q, int(Q.argmax())


def working(reservations, chi, demand):
    """(39) Per-link history of nominal flow reservations. Used for activity only."""
    return np.array([sum(r for r in group if not (chi and demand > .5) or r > .5)
                     for group in reservations], float)


def switch_charge(heat, order, weight, cold):
    """(40–41) The ordering term is added even when heat is zero."""
    return order + weight * (1. if heat == 0 else cold * max(0., 1.-heat/6.))


def path_score(base, demand, q, working_load, heat, order_index, profile):
    """(38–45) Same-pod path, one aggregation switch. See Research/engine.py
    for multiple aggregation/core switches. base is measured rate / capacity."""
    wA, wL, cold, aA, guard, slope, mice, mix, barrier = profile
    v = base + demand / C
    idle = np.count_nonzero((working_load == 0) & (q == 0))
    charge = switch_charge(heat, aA * order_index / 2., wA, cold)
    act = (charge + wL * idle) * (mice if demand <= .5 else 1.)
    peak = v.max()
    # TODO 09 | Eq. 43–45 | Rank both paths
    # প্রথমে mean ও peak, তারপর guard অতিক্রমের অংশ। risk-এর জন্য আগে ও পরের বর্গের পার্থক্য নিন।
    # Define load, queue, risk and score. Keep the existing return line.
    raise NotImplementedError("Task 09")
    return v, charge, act, load, queue, risk, score


def rank(scores, valid):
    """(46) First feasible minimum wins ties."""
    if not np.any(valid):
        return None
    return int(np.argmin(np.where(valid, scores, np.inf)))


def vector(kj, peak, clr, sd, delay_s, blocks, interval=3, total=60):
    """(47) The two utilization inputs are fractions."""
    return np.array([kj*total/interval, 100*peak, 100*clr, sd,
                     1e6*delay_s, blocks/interval])


def reward(z, reference, risk=.55):
    """(48–49) Return weights, clipped differences and relative reward."""
    w = np.array([1, .5*risk, 5*risk, 130*risk, .065*risk, 2])
    delta = z - reference
    # TODO 10 | Eq. 49 | Measure reward
    # শুধু পঞ্চম component clip করুন। cost কমলে reward বাড়বে।
    # Return (w, delta, reward_scalar). Leave the original inputs unchanged.
    raise NotImplementedError("Task 10")


def target(r, online, frozen, terminal=False):
    """(50) One successor state. Evaluate the online winner in the frozen net."""
    # TODO 11 | Eq. 50 | Compute a target
    # Online network দিয়ে index নিন। সেই index-এর মান দেখুন frozen network-এ।
    # Return (online_index, scalar_target) including on the last step.
    raise NotImplementedError("Task 11")


def smooth(u, k):
    """(51) Works on scalars and arrays."""
    a = np.abs(u)
    return np.where(a < k, a**2/(2*k), a-k/2)


def loss(errors):
    """(52) Errors = current Q minus target for all six branches."""
    # TODO 12 | Eq. 52 | Separate ranking and bias
    # ছয়টি error থেকে তাদের গড় বাদ দিন। গড় error-এর জন্য আলাদা penalty রাখুন।
    # Return one scalar loss for the six branches.
    raise NotImplementedError("Task 12")


def exploration(episode):
    """(53) Number episodes starting from 1."""
    return max(.02, 1.-(episode-1)/225.)


def validation(E, peak_pct, clr_pct, sd, delay_us, fcr_pct):
    """(54) Pilot selection only. Lower is preferred."""
    return E + .33*peak_pct + 3.3*clr_pct + 86*sd + .043*delay_us - fcr_pct


def reporting(done, requests, path_total_us, ctrl_total_us, E, ref_E):
    """(55–57) Totals cover one trace. Energy arguments are matching means."""
    if requests <= 0 or ref_E <= 0:
        raise ValueError("Need a nonempty workload and positive reference energy")
    # TODO 13 | Eq. 55–57 | Report comparable metrics
    # FCR-এর হরে সব request রাখুন। মোট সময় ভাগ করুন একটি trace-এর request দিয়ে।
    # Return (completion_pct, mean_time_us, savings_pct).
    raise NotImplementedError("Task 13")



def fabric4():
    """Construct all 64 directed links. Return the two same-pod paths."""
    edges = []
    for pod in range(4):
        for j in range(2):
            agg = 8 + 2*pod + j
            for peer in [2*pod, 2*pod+1, 16+2*j, 17+2*j]:
                edges.extend([(agg, peer), (peer, agg)])
    pair = [[edges.index((0, a)), edges.index((a, 1))] for a in [8, 9]]
    return np.array(edges), np.array(pair)


def snapshot(profile_id):
    """Hold four earlier assignments fixed. Only the fifth route can differ."""
    # [wA, wL, cold, aA, guard, slope, mice, mix, barrier, chi]
    profiles = [
        [3.0, 0.005, 1.0, 0.21, 0.68, 8.0, 2.0, 0.4, 0.0, 1.0],
        [3.0, 0.04, 1.0, 0.02, 0.72, 5.0, 2.0, 0.0, 45.0, 0.0],
        [2.0, 0.002, 0.5, 0.06, 0.65, 2.0, 2.0, 0.95, 0.0, 1.0],
        [2.0, 0.015, 0.2, 0.06, 0.62, 2.0, 2.0, 0.4, 0.0, 1.0],
        [3.0, 0.04, 1.0, 0.09, 0.68, 15.0, 0.5, 0.95, 180.0, 0.0],
        [2.0, 0.025, 0.7, 0.02, 0.6, 16.0, 3.0, 0.4, 45.0, 0.0],
    ]
    *p, chi = profiles[profile_id]
    edges, paths = fabric4()
    L = np.zeros(64)
    L[paths[0]] = 4*2.
    head, valid = admission(L, paths, 2.)
    q = np.zeros(64)
    rank_data = []
    for j, path in enumerate(paths):
        active = working([[2.]*4 if j == 0 else []]*2, chi, 2.)
        heat = np.sum(active + 1e-10*((active>0) | (q[path]>0)))
        rank_data.append(path_score(L[path]/C, 2., q[path], active, heat, j, p))
    win = rank([row[-1] for row in rank_data], valid)
    x, after = commit(L, paths, valid, win, 2.)
    incidence = np.zeros((5,64), bool)
    for i in range(5):
        incidence[i,paths[0 if i < 4 else win]] = True
    src = np.array([0,0,1,1,0])
    dst = np.array([2,2,3,3,2])
    R = np.full(5,1.2)
    r = offer(np.full(5,2.), np.array([1,1,1,1,1.2]), R)
    A = r @ incidence
    u, peak, mean, sd, clr = utilization(A)
    per, out, inc, host, beta, g, left = service(r,src,dst,incidence,A,R)
    newq, overflow, pathdelay, D = backlog(q,A,incidence)
    y,z,rho,pl,ps,P = power(A,q,u,edges,4)
    stats = np.array([energy([P]),peak,sd,D])
    return locals()



TASKS = [
    ('06–07', 'Find the bottleneck', 'প্রতি path-এর link ID দিয়ে residual নিন। একেকটি row-র সবচেয়ে ছোট মানটি demand-এর সঙ্গে তুলনা করুন।', 'paths has shape (routes, hops). Reduce over hops. Allow EPS at equality.'),
    ('10', 'Cap the rate', 'এক ধাপে বাকি data-র বেশি পাঠানো যায় না। Gbit-কে seconds দিয়ে ভাগ করুন।', 'Use elementwise minimum for two arrays. Never replace the demand array in place.'),
    ('12–15', 'Count busy links', 'আগে utilization ১-এ থামান। অব্যবহৃত link-ও গড়ের মধ্যে থাকবে।', 'Use the population SD. The mean of a Boolean array is a fraction. Include exactly 0.8.'),
    ('18–20', 'Share capacity', 'প্রতি flow-এর source ও destination খুঁজুন। পথে নেই এমন link যেন minimum না কমায়।', 'Broadcast np.where over the incidence matrix. Fill unused entries with 1. Rate times DT gives volume.'),
    ('21–23', 'Track a virtual queue', 'আগে সীমাহীন backlog বের করুন। overflow হিসাব করার আগে সেটি রেখে দিন।', 'Clip to [0, BUF]. Multiply incidence by the midpoint delay vector. Guard the empty case.'),
    ('25–27', 'Account for power', 'Switch-এর জন্য capped u ব্যবহার করবেন না। প্রতিটি incident link-এর A/C নিন।', 'Use incident() and degree. Switch sleep/idle/max = 15/150/162. Link = 0.3/3/4.'),
    ('31', 'Mask illegal actions', 'কোনো বৈধ পথ না থাকলে None দিন। অবৈধ Q-এর জায়গায় খুব ছোট মান রাখুন।', 'Use negative infinity, not zero. Return the original zero-based index.'),
    ('35–37', 'Evaluate the network', 'দুইটি layer-এর প্রতিটির পর negative মান শূন্য করুন। একই hidden output দুই head-এ দিন।', 'Use @ for matrix products. Subtract mean advantage once, after adding state value.'),
    ('43–45', 'Rank both paths', 'প্রথমে mean ও peak, তারপর guard অতিক্রমের অংশ। risk-এর জন্য আগে ও পরের বর্গের পার্থক্য নিন।', 'Sum the increments above 0.74 per link. Multiply the risk weight once. Add sum(q/BUF).'),
    ('49', 'Measure reward', 'শুধু পঞ্চম component clip করুন। cost কমলে reward বাড়বে।', 'Compute a fresh delta array. Clip position 4 to ±150. Use the negative dot product divided by 10.'),
    ('50', 'Compute a target', 'Online network দিয়ে index নিন। সেই index-এর মান দেখুন frozen network-এ।', 'For a terminal step, the future term must vanish. Otherwise discount by 0.82 to the third power.'),
    ('52', 'Separate ranking and bias', 'ছয়টি error থেকে তাদের গড় বাদ দিন। গড় error-এর জন্য আলাদা penalty রাখুন।', 'Use smooth twice, on centered errors with 0.3 and on their mean before centering with 1. Weight the latter by 0.35.'),
    ('55–57', 'Report comparable metrics', 'FCR-এর হরে সব request রাখুন। মোট সময় ভাগ করুন একটি trace-এর request দিয়ে।', 'FCR and savings are percentages. Use the matching reference mean as the energy denominator.'),
]

def check(i):
    """Fixed test inputs do not depend on another unfinished exercise."""
    def close(x,y):
        np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
    arr=np.array
    if i == 1:
        h,v=admission([7,8,3,1],arr([[0,1],[2,3]]),2)
        close(h,[2,7]); close(v,[True,True])
        close(admission([9,8,3,1],arr([[0,1],[2,3]]),2)[1],[False,True])
    if i == 2:
        close(offer(arr([2.,2.]),arr([1.2,.8]),arr([1.2,.02])),[2.4,.4])
    if i == 3:
        u,p,m,s,z=utilization(arr([0.,8.,12.,0.]))
        close(u,[0,.8,1,0]); close([p,m,s,z],[1,.45,np.sqrt(.2075),.5])
    if i == 4:
        r=arr([6.,6.,1.]); src=arr([0,0,1]); dst=arr([1,2,0])
        H=arr([[1,0],[0,1],[0,1]],bool)
        out=service(r,src,dst,H,r@H,np.ones(3))
        close(out[3],[5/6,5/6,1]); close(out[-1],[.75,.75,.95])
        H=arr([[1,0],[1,0],[0,1]],bool)
        close(service(r,arr([0,1,2]),dst,H,r@H,np.ones(3))[5],[5,5,1])
    if i == 5:
        out=backlog(arr([.08,.03]), arr([11.,0.]), arr([[1,1],[0,1]]))
        close(out[0],[.1,0]);close(out[1],[.03,0]);close(out[2],[.0105,.0015]);close(out[3],.006)
        close(backlog(np.zeros(2),np.zeros(2),np.zeros((0,2)))[3],0.)
    if i == 6:
        edges,paths=fabric4()
        A=np.zeros(64); A[paths[0]]=10.4
        out=power(A,np.zeros(64),np.minimum(A/10,1),edges,4)
        close(out[2][8],.26);close(out[-1],1550.96)
        close(power(np.zeros(64),np.zeros(64),np.zeros(64),edges,4)[-1],1399.2)
    if i == 7:
        assert masked_choice([-.5,.8,-.3],[True,False,True])==2
        assert masked_choice([.2,.1],[False,False]) is None
    if i == 8:
        weights=[np.eye(2),arr([-1,0]),np.eye(2),arr([0,1]),
                 np.eye(2),arr([0,1]),arr([[.5,1]]),arr([1])]
        h1,h2,a,v,q,j=network(arr([0.,2.]),weights)
        close(h1,[0,2]);close(h2,[0,3]);close(a,[0,4]);close(v,4);close(q,[2,6]);assert j==1
    if i == 9:
        p=[2.,.025,.7,.02,.6,16.,3.,.4,45.]
        out=path_score(arr([.8,.8]),2.,np.zeros(2),arr([8,8]),16.,0,p)
        close(out[3:],[7.4,0.,.128,13.16])
        out=path_score(arr([0.,.2]),1.,arr([.02,0]),arr([0.,2.]),6.,1,p)
        close(out[3:],[.26,.2,0,.47])
    if i == 10:
        z=arr([169.,68.,.5,.17,5.,0]); ref=arr([170.,70.,.6,.18,15.,0])
        close(reward(z,ref)[2],.28975)
        z[4]=300;close(reward(z,ref)[1][4],150); close(z[4],300)
    if i == 11:
        on=arr([.1,.3,.8]); frozen=arr([.9,.1,.5])
        close(target(.28975,on,frozen),[2,.565434])
        close(target(.28975,on,frozen,True),[2,.28975])
    if i == 12:
        close(loss(arr([-.6,-.2,0,.2,.4,.8])),.2406388888889)
        close(loss(np.ones(6)),.175)
    if i == 13:
        close(reporting(90,100,410.,20.,180.,200.),[90,4.3,10])
        close(reporting(9,10,30.,0.,22.,20.),[90,3,-10])


def main():
    p=argparse.ArgumentParser(description="DQN-H practice")
    p.add_argument('--task',type=int,choices=range(1,14))
    p.add_argument('--hint',action='store_true')
    p.add_argument('--demo',action='store_true')
    a=p.parse_args()
    selected=[a.task] if a.task and not a.demo else range(1,14)
    score=0
    for i in selected:
        eq,title,hint,tip=TASKS[i-1]
        try:
            check(i)
            status='PASS'
            score+=1
        except NotImplementedError:
            status='TODO'
        except Exception as exc:
            status='RETRY'
            print(type(exc).__name__,str(exc)[:340])
        print(f'{i:02}  {status:<5}  Eq. {eq:<6}  {title}')
        if a.hint and status!='PASS':
            print('    '+hint+'\n    '+tip)
    print(f'Completed {score}/{len(selected)} selected exercises')
    if a.demo:
        if score<13:
            print("Finish remaining exercises, then use --demo again.")
            return
        for j in [3,5]:
            d=snapshot(j)
            print(f"Profile {j}: path {d['win']+1}, {d['P']:.2f} W, delay {d['D']*1e6:.1f} us")
    if score<len(selected) and not a.hint:
        print("Run again with --hint for a second clue.")


if __name__=='__main__':
    main()
