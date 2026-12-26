"""File names of every export: <what>_<processor>_<vector width>_<start of the run>.<ext>, so that runs of different computers can lie side by side."""
import platform, re, time


def cpu_model():
    try:
        line = next(l for l in open('/proc/cpuinfo') if l.startswith(('model name', 'Model', 'Hardware')))
        return line.split(':', 1)[1].strip()
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def slug(model):
    s = re.sub(r'\((R|TM|tm|r)\)', '', model or 'unknown-cpu'); s = re.sub(r'\b(CPU|with Radeon Graphics)\b|@', ' ', s)
    return re.sub(r'[^A-Za-z0-9.]+', '-', s).strip('-.') or 'unknown-cpu'


def width(vector_bytes): return {16: 'sse', 32: 'avx2', 64: 'avx512'}.get(int(vector_bytes or 0), f'v{int(vector_bytes or 0) * 8}')


def stamp(t=None): return time.strftime('%Y%m%d-%H%M%S', time.localtime(t))


def name(what, model, vector_bytes, when, ext): return f'{what}_{slug(model)}_{width(vector_bytes)}_{when}.{ext}'


def of_constants(what, constants, when=None, ext='json'):
    """for a constants file (or what was computed on it): the processor it was calibrated on; `unknown-cpu` for a file that does not say"""
    meta = constants.get('meta') or {}; vb = (constants.get('constants', {}).get('vector_bytes') or {}).get('value') or 32
    return name(what, meta.get('cpu_model'), vb, when or stamp(), ext)
