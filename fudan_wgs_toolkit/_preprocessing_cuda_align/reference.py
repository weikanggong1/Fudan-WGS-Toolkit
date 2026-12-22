"""Build-time reference lookup accelerators for the SHA-pinned BWA 0.7.17 tree."""
from __future__ import annotations

import hashlib
from pathlib import Path


_BNTSEQ_SHA256 = '97d040122088550a774fd10c926d56be1f569f5664e40e4a0809a1d2b292682b'

_LOOKUP = r"""
/* Fudan WGS Toolkit. A cache entry is only a hint. Always verify its range
 * against this dictionary before returning it, even on successive reads.
 * In particular these hints never contain a pointer to a prior reference.
 */
static inline int fw_in_contig(const bntseq_t *b, int rid, int64_t x)
{
    return (unsigned)rid < (unsigned)b->n_seqs &&
           x >= b->anns[rid].offset &&
           x < (rid + 1 == b->n_seqs ? b->l_pac : b->anns[rid+1].offset);
}

int bns_pos2rid(const bntseq_t *bns, int64_t pos_f)
{
    static __thread int hints[4096];
    unsigned key = ((uint64_t)pos_f >> 20) & 4095u;
    int rid = hints[key];
    if (fw_in_contig(bns, rid, pos_f)) return rid;
    rid = fw_original_pos2rid(bns, pos_f);
    hints[key] = rid;
    return rid;
}
"""

_SECOND = r"""
    if (rb < re) {
        int64_t other = bns_depos(bns, re - 1, &is_rev);
        if (fw_in_contig(bns, rid_b, other)) return rid_b;
    }
"""


def _packed_table(reverse: bool) -> str:
    # Store individual bytes so that unaligned four-base writes via memcpy
    # have no host byte order or aliasing assumptions.
    name = 'fw_pac_rc' if reverse else 'fw_pac_fw'
    rows = []
    for byte in range(256):
        bases = [(byte >> shift) & 3 for shift in (6, 4, 2, 0)]
        if reverse:
            bases = [3 - x for x in reversed(bases)]
        rows.append('{' + ','.join(map(str, bases)) + '}')
    return ('static const uint8_t ' + name + '[256][4] = {\n' +
            ',\n'.join(','.join(rows[i:i + 8]) for i in range(0, 256, 8)) +
            '\n};\n')


def _unpack(reverse: bool) -> str:
    # Only aligned, fully included input bytes can enter the unrolled loop.
    # The final 0..3 bases use the original one-base PAC accessor.
    initial, condition, advance, align = (
        ('end_f', 'k > beg_f', '--k', '(k & 3) != 3') if reverse else
        ('beg', 'k < end', '++k', '(k & 3) != 0'))
    op = '-' if reverse else '+'
    single = ('3 - ' if reverse else '') + '_get_pac(pac, k)'
    table = 'fw_pac_rc' if reverse else 'fw_pac_fw'
    copies = '\n'.join(
        f'                memcpy(seq + l + {4*i}, {table}[pac[(k>>2) {op} {i}]], 4);'
        for i in range(4))
    return f"""
            for (k = {initial}; {condition} && {align}; {advance})
                seq[l++] = {single};
            while (*len - l >= 16) {{
{copies}
                k {op}= 16;
                l += 16;
            }}
            while (*len - l >= 4) {{
                memcpy(seq + l, {table}[pac[k >> 2]], 4);
                k {op}= 4;
                l += 4;
            }}
            for (; {condition}; {advance}) seq[l++] = {single};
"""


def patch_reference(source):
    """Patch a fresh extracted tree in place. Preserve the upstream license."""
    path = Path(source) / 'bntseq.c'
    raw = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(raw).hexdigest() != _BNTSEQ_SHA256:
        raise RuntimeError('Unexpected BWA reference source')
    data = raw.decode('utf-8')

    def sub(anchor, replacement):
        nonlocal data
        if data.count(anchor) != 1:
            raise RuntimeError('Unexpected BWA reference layout')
        data = data.replace(anchor, replacement)

    sub('\nint bns_pos2rid(', '\nstatic int fw_original_pos2rid(')
    sub('\nint bns_intv2rid(', _LOOKUP + '\nint bns_intv2rid(')
    sub('\n\trid_e = rb < re?', _SECOND + '\n\trid_e = rb < re?')
    tables = '\n#include <string.h>\n' + _packed_table(False) + _packed_table(True)
    sub('\nuint8_t *bns_get_seq(', tables + '\nuint8_t *bns_get_seq(')
    for reverse, start in ((True, 'end_f'), (False, 'beg')):
        begin = data.index('\t\t\tfor (k = ' + start + ';', data.index('uint8_t *bns_get_seq('))
        end = data.index(';\n', data.index('seq[l++]', begin)) + 2
        sub(data[begin:end], _unpack(reverse))
    path.write_bytes(data.encode('utf-8'))
