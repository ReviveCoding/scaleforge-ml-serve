"""Future host telemetry schema 2; never append to historical host.csv."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import time

FIELDS = ['unix','load1','load5','cpu_user','cpu_nice','cpu_system','cpu_idle','cpu_iowait','cpu_irq','cpu_softirq','cpu_steal','available_kib',
          'telemetry_schema','gpu_selector','gpu_uuid','gpu_temp_c','gpu_util_pct','gpu_mem_mib','gpu_power_w','gpu_status']


def gpu_sample(selector, run=subprocess.run):
    missing = ['2', selector, '', '', '', '', '', 'invalid_output']
    try:
        ans = run(['nvidia-smi', '--id='+selector,
                   '--query-gpu=uuid,temperature.gpu,utilization.gpu,memory.used,power.draw',
                   '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=12)
        if ans.returncode:
            missing[-1] = 'command_failed'
            return missing
        rows = list(csv.reader(io.StringIO(ans.stdout), skipinitialspace=True))
        if len(rows) != 1 or len(rows[0]) != 5:
            return missing
        uuid, *values = [v.strip() for v in rows[0]]
        if not uuid.startswith('GPU-') or not all(math.isfinite(float(v)) for v in values):
            return missing
        if selector.startswith('GPU-') and selector != uuid:
            return missing
        return ['2', selector, uuid, *values, 'ok']
    except subprocess.TimeoutExpired:
        missing[-1] = 'timeout'
    except OSError:
        missing[-1] = 'command_unavailable'
    except (ValueError, csv.Error):
        pass
    return missing


def host_sample():
    avg = os.getloadavg()
    ticks = Path('/proc/stat').read_text().splitlines()[0].split()[1:9]
    mem = next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    return avg[:2], ticks, mem


def sample(selector, gpu_reader=gpu_sample, host_reader=host_sample, clock=time.time):
    avg, ticks, mem = host_reader()
    return [clock(), *avg, *ticks, mem, *gpu_reader(selector)]


def main(output, status_root, selector):
    # Exclusive creation deliberately requires a new filename after interruption.
    with output.open('x', newline='') as f:
        out = csv.writer(f); out.writerow(FIELDS)
        while not ((status_root/'cpu.status').exists() and (status_root/'gpu.status').exists()):
            out.writerow(sample(selector)); f.flush(); time.sleep(20)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--status-root', type=Path, required=True)
    p.add_argument('--gpu', required=True, help='nvidia-smi GPU UUID or index')
    args = p.parse_args(); main(args.output, args.status_root, args.gpu)
