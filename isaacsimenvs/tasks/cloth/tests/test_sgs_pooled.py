"""SGS pooled over processes (gloo, 2 CPU processes): each bucket's estimate is its H most recent outcomes across
both processes, not each process's own window."""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
from isaacsimenvs.tasks.cloth.mdp.goal_curriculum import SuccessGuidedSampler  # noqa: E402


def _worker(rank, world, port, q):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    s = SuccessGuidedSampler(1, 2, history=4)
    # bucket 0: rank 0 records 6 failures early (steps 0-5), rank 1 records 4 successes late (steps 10-13)
    # -> the 4 most recent across both are rank 1's successes: pooled p = 1.0 (rank 0 alone: 0.0)
    # bucket 1: rank 0 one success at step 20, rank 1 one failure at step 21 -> pooled p = 0.5 over 2 outcomes
    for step in range(25):
        if rank == 0 and step < 6:
            s.record(torch.tensor([0]), torch.tensor([False]))
        if rank == 1 and 10 <= step < 14:
            s.record(torch.tensor([0]), torch.tensor([True]))
        if rank == 0 and step == 20:
            s.record(torch.tensor([1]), torch.tensor([True]))
        if rank == 1 and step == 21:
            s.record(torch.tensor([1]), torch.tensor([False]))
        s.tick()
    local = s.p().tolist()
    s.sync()
    q.put((rank, local, s.p().tolist(), s.counts()[0].tolist(), s.counts()[1].tolist()))
    dist.destroy_process_group()


def test_pooled_estimate_is_the_most_recent_across_processes():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = 29500 + os.getpid() % 1000
    ps = [ctx.Process(target=_worker, args=(r, 2, port, q)) for r in range(2)]
    [p.start() for p in ps]
    out = sorted(q.get(timeout=120) for _ in ps)
    [p.join(timeout=60) for p in ps]
    (_, l0, p0, tot0, win0), (_, l1, p1, tot1, win1) = out
    assert l0[0] == 0.0 and l1[0] == 1.0                     # each alone sees only its own
    assert p0 == p1 and abs(p0[0] - 1.0) < 1e-6              # pooled: the 4 latest = rank 1's 4 successes
    assert abs(p0[1] - 0.5) < 1e-6 and win0[1] == 2          # 2 outcomes in window, one each
    assert tot0 == [10.0, 2.0] and win0[0] == 4              # episodes ever summed; window capped at H
