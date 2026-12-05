import csv
import math
import os
from dataclasses import dataclass
from decimal import Decimal, localcontext

import matplotlib.pyplot as plt

OUT = 'lab2_results'
os.makedirs(OUT, exist_ok=True)


class BudgetExceeded(Exception):
    pass


class Evaluations:
    def __init__(self, func, a, b, budget=None):
        if budget is not None and budget < 3:
            raise ValueError('Бюджет должен быть не меньше 3')
        self.func = func
        self.budget = budget
        self.cache = {}
        self.nf = 0
        self.get(a)
        self.get(b)

    def get(self, x, final=False):
        if x in self.cache:
            return self.cache[x]
        limit = self.budget if final else (None if self.budget is None else self.budget - 1)
        if limit is not None and self.nf >= limit:
            raise BudgetExceeded
        fx = self.func(x)
        self.nf += 1
        self.cache[x] = fx
        return fx

    def can(self, *xs):
        if self.budget is None:
            return True
        missing = {x for x in xs if x not in self.cache}
        return self.nf + len(missing) <= self.budget - 1


@dataclass
class Result:
    method: str
    x: float
    fx: float
    a: float
    b: float
    iterations: int
    nf: int
    reason: str
    history: list

    @property
    def L(self):
        return self.b - self.a


def finish(method, ev, a, b, steps, history, reason):
    x = (a + b) / 2
    try:
        fx = ev.get(x, final=True)
    except BudgetExceeded:
        fx = float('nan')
        reason = 'budget_without_final_value'
    return Result(method, x, fx, a, b, steps, ev.nf, reason, history)


def grid(func, a, b, eps=1e-4, budget=None, cap=100000):
    ev = Evaluations(func, a, b, budget)
    planned = max(2, math.ceil((b - a) / eps) + 1)
    if budget is None and planned > cap:
        return Result('grid', math.nan, math.nan, a, b, 0, ev.nf,
                      'grid_limit_exceeded', [])
    n = min(planned, cap) if budget is None else min(planned, budget - 1)
    n = max(2, n)
    xs = [a + (b - a) * i / (n - 1) for i in range(n)]
    best_i = 0
    best_val = float('inf')
    for i, x in enumerate(xs):
        try:
            fx = ev.get(x)
        except BudgetExceeded:
            break
        if fx < best_val:
            best_i, best_val = i, fx
    low = xs[max(0, best_i - 1)]
    high = xs[min(n - 1, best_i + 1)]
    if best_i == 0:
        high = xs[1]
    if best_i == n - 1:
        low = xs[-2]
    history = [{'k': 0, 'a': a, 'b': b, 'c': xs[best_i], 'd': None,
                'fc': best_val, 'fd': None, 'new_a': low, 'new_b': high,
                'step': 'grid'}]
    reason = 'accuracy' if high - low <= 2 * eps else ('budget' if budget is not None else 'grid_limit_exceeded')
    return finish('grid', ev, low, high, n, history, reason)


def dichotomy(func, a, b, eps=1e-4, budget=None, delta=None, maxiter=10000):
    ev = Evaluations(func, a, b, budget)
    if delta is None:
        delta = eps / 5
    if not 0 < delta < 2 * eps:
        raise ValueError('Нужно 0 < delta < 2 eps')
    history = []
    reason = 'accuracy'
    while b - a > 2 * eps and len(history) < maxiter:
        mid = (a + b) / 2
        c, d = mid - delta / 2, mid + delta / 2
        if not (a < c < d < b):
            reason = 'rounding'
            break
        if not ev.can(c, d):
            reason = 'budget'
            break
        fc, fd = ev.get(c), ev.get(d)
        old_a, old_b = a, b
        if fc <= fd:
            b = d
        else:
            a = c
        history.append({'k': len(history) + 1, 'a': old_a, 'b': old_b,
                        'c': c, 'd': d, 'fc': fc, 'fd': fd,
                        'new_a': a, 'new_b': b, 'step': 'dichotomy'})
    if len(history) >= maxiter and b - a > 2 * eps:
        reason = 'maxiter'
    return finish('dichotomy', ev, a, b, len(history), history, reason)


def golden(func, a, b, eps=1e-4, budget=None, maxiter=10000):
    ev = Evaluations(func, a, b, budget)
    phi = (math.sqrt(5) - 1) / 2
    history = []
    reason = 'accuracy'
    if b - a <= 2 * eps:
        return finish('golden', ev, a, b, 0, history, reason)
    c, d = b - phi * (b - a), a + phi * (b - a)
    if not ev.can(c, d):
        return finish('golden', ev, a, b, 0, history, 'budget')
    fc, fd = ev.get(c), ev.get(d)
    while b - a > 2 * eps and len(history) < maxiter:
        old_a, old_b = a, b
        old_c, old_d, old_fc, old_fd = c, d, fc, fd
        if fc <= fd:
            new_a, new_b = a, d
            nc = new_b - phi * (new_b - new_a)
            nd, nfd = c, fc
            if not (new_a < nc < nd < new_b):
                reason = 'rounding'
                break
            if not ev.can(nc):
                reason = 'budget'
                break
            nfc = ev.get(nc)
        else:
            new_a, new_b = c, b
            nd = new_a + phi * (new_b - new_a)
            nc, nfc = d, fd
            if not (new_a < nc < nd < new_b):
                reason = 'rounding'
                break
            if not ev.can(nd):
                reason = 'budget'
                break
            nfd = ev.get(nd)
        a, b, c, d, fc, fd = new_a, new_b, nc, nd, nfc, nfd
        history.append({'k': len(history) + 1, 'a': old_a, 'b': old_b,
                        'c': old_c, 'd': old_d, 'fc': old_fc, 'fd': old_fd,
                        'new_a': a, 'new_b': b, 'step': 'golden'})
    if len(history) >= maxiter and b - a > 2 * eps:
        reason = 'maxiter'
    return finish('golden', ev, a, b, len(history), history, reason)


def fibonacci_numbers(n):
    fs = [0, 1]
    for _ in range(n - 1):
        fs.append(fs[-1] + fs[-2])
    return fs


def fibonacci(func, a, b, eps=1e-4, budget=None, maxiter=10000):
    ev = Evaluations(func, a, b, budget)
    fs = [0, 1]
    while fs[-1] < (b - a) / eps:
        fs.append(fs[-1] + fs[-2])
    n = max(len(fs) - 1, 4)
    while len(fs) <= n:
        fs.append(fs[-1] + fs[-2])
    history = []
    reason = 'accuracy'
    if b - a <= 2 * eps:
        return finish('fibonacci', ev, a, b, 0, history, reason)
    m = n
    c = a + fs[m - 2] / fs[m] * (b - a)
    d = a + fs[m - 1] / fs[m] * (b - a)
    if not ev.can(c, d):
        return finish('fibonacci', ev, a, b, 0, history, 'budget')
    fc, fd = ev.get(c), ev.get(d)
    while b - a > 2 * eps and m > 3 and len(history) < maxiter:
        old_a, old_b = a, b
        old_c, old_d, old_fc, old_fd = c, d, fc, fd
        if fc <= fd:
            b = d
            if m - 1 > 3:
                nd, nfd = c, fc
                nc = a + fs[m - 3] / fs[m - 1] * (b - a)
                if not a < nc < nd < b:
                    reason = 'rounding'
                    break
                if not ev.can(nc):
                    reason = 'budget'
                    break
                nfc = ev.get(nc)
        else:
            a = c
            if m - 1 > 3:
                nc, nfc = d, fd
                nd = a + fs[m - 2] / fs[m - 1] * (b - a)
                if not a < nc < nd < b:
                    reason = 'rounding'
                    break
                if not ev.can(nd):
                    reason = 'budget'
                    break
                nfd = ev.get(nd)
        history.append({'k': len(history) + 1, 'a': old_a, 'b': old_b,
                        'c': old_c, 'd': old_d, 'fc': old_fc, 'fd': old_fd,
                        'new_a': a, 'new_b': b, 'step': 'fibonacci',
                        'ratio': fs[m - 1] / fs[m]})
        m -= 1
        if m > 3 and b - a > 2 * eps:
            c, d, fc, fd = nc, nd, nfc, nfd
    if b - a > 2 * eps and reason == 'accuracy':
        mid = (a + b) / 2
        delta = min(eps / 5, (b - a) / 100)
        c, d = mid - delta / 2, mid + delta / 2
        if a < c < d < b and ev.can(c, d):
            fc, fd = ev.get(c), ev.get(d)
            old_a, old_b = a, b
            if fc <= fd:
                b = d
            else:
                a = c
            history.append({'k': len(history) + 1, 'a': old_a, 'b': old_b,
                            'c': c, 'd': d, 'fc': fc, 'fd': fd,
                            'new_a': a, 'new_b': b, 'step': 'fibonacci_last'})
        elif not ev.can(c, d):
            reason = 'budget'
        else:
            reason = 'rounding'
    if b - a > 2 * eps and reason == 'accuracy':
        reason = 'fibonacci_resolution'
    if len(history) >= maxiter and b - a > 2 * eps:
        reason = 'maxiter'
    return finish('fibonacci', ev, a, b, len(history), history, reason)


def brent(func, a, b, eps=1e-4, budget=None, maxiter=10000):
    ev = Evaluations(func, a, b, budget)
    x = w = v = (a + b) / 2
    if not ev.can(x):
        return finish('brent', ev, a, b, 0, [], 'budget')
    fx = fw = fv = ev.get(x)
    e = d = 0.0
    history = []
    reason = 'accuracy'
    phi2 = (3 - math.sqrt(5)) / 2
    while b - a > 2 * eps and len(history) < maxiter:
        m = (a + b) / 2
        old_e = e
        kind = 'golden'
        acceptable = False
        if abs(old_e) > eps / 10 and x != w and x != v and w != v:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2 * (q - r)
            if q > 0:
                p = -p
            q = abs(q)
            if q > 0 and abs(p) < abs(0.5 * q * old_e) and q * (a - x) < p < q * (b - x):
                candidate = x + p / q
                if a + eps / 10 < candidate < b - eps / 10 and abs(candidate - x) >= eps / 10:
                    d = p / q
                    acceptable = True
                    kind = 'parabolic'
        if not acceptable:
            e = a - x if x >= m else b - x
            d = phi2 * e
        else:
            e = old_e
        if abs(d) < eps / 10:
            d = eps / 10 if d >= 0 else -eps / 10
        u = x + d
        if not a < u < b or u == x:
            reason = 'rounding'
            break
        if not ev.can(u):
            reason = 'budget'
            break
        fu = ev.get(u)
        old_a, old_b = a, b
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        history.append({'k': len(history) + 1, 'a': old_a, 'b': old_b,
                        'c': u, 'd': x, 'fc': fu, 'fd': fx,
                        'new_a': a, 'new_b': b, 'step': kind})
    if len(history) >= maxiter and b - a > 2 * eps:
        reason = 'maxiter'
    return finish('brent', ev, a, b, len(history), history, reason)


METHODS = {'grid': grid, 'dichotomy': dichotomy,
           'golden': golden, 'fibonacci': fibonacci, 'brent': brent}

C = 0.37
R = 0.4
FUNCTIONS = {
    'f1_x': lambda x: x,
    'f2_minus_x': lambda x: -x,
    'f3_square': lambda x: (x - C) ** 2,
    'f4_abs': lambda x: abs(x - C),
    'f5_fourth': lambda x: (x - C) ** 4,
    'f6_plateau': lambda x: max(abs(x - C) - R, 0) ** 2,
    'f0_constant': lambda x: 1.0,
    'f_boundary': lambda x: (x - 2) ** 2,
}


def reference(name, a=-2, b=2):
    if name == 'f1_x':
        return a, a, a
    if name == 'f2_minus_x':
        return -b, b, b
    if name == 'f6_plateau':
        return 0.0, max(a, C - R), min(b, C + R)
    if name == 'f0_constant':
        return 1.0, a, b
    if name == 'f_boundary':
        return 0.0, b, b
    return 0.0, C, C


def metrics(res, name, interval=(-2, 2)):
    fstar, lo, hi = reference(name, *interval)
    ex = max(lo - res.x, 0, res.x - hi) if math.isfinite(res.x) else math.nan
    ef = res.fx - fstar
    return ex, ef


def save_csv(file, rows):
    if not rows:
        return
    with open(os.path.join(OUT, file), 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row_of(res, name, setting, interval=(-2, 2)):
    ex, ef = metrics(res, name, interval)
    return {'function': name, 'method': res.method, 'setting': setting,
            'Nf': res.nf, 'iterations': res.iterations, 'L': res.L,
            'x': res.x, 'fx': res.fx, 'Ex': ex, 'Ef': ef,
            'stop_reason': res.reason}


def plot_lines(x, series, file, xlabel, ylabel, logx=False, logy=False):
    plt.figure(figsize=(9, 5))
    for name, ys in series.items():
        plt.plot(x, ys, marker='o', label=name)
    if logx:
        plt.xscale('log')
    if logy:
        plt.yscale('log')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, file), dpi=190)
    plt.close()


def main():
    print('ЛР 2: поиск минимума без производной')
    print('Все результаты сохраняются в', OUT)
    eps = 1e-4
    f = FUNCTIONS['f3_square']

    print('\nРаздел 3: длины интервала и коэффициенты сокращения')
    for method in ('dichotomy', 'golden', 'fibonacci'):
        res = METHODS[method](f, -2, 2, eps=1e-6)
        h = res.history
        save_csv('03_history_' + method + '.csv', h)
        Ls = [4.0] + [e['new_b'] - e['new_a'] for e in h]
        ks = list(range(len(Ls)))
        rs = [Ls[i+1] / Ls[i] for i in range(len(Ls)-1)]
        plot_lines(ks, {method: Ls}, '03_L_' + method + '.png', 'Итерация', 'Lk', logy=True)
        plot_lines(list(range(len(rs))), {method: rs}, '03_ratio_' + method + '.png', 'Итерация', 'L(k+1)/Lk')
        print(method, 'Nf=', res.nf, 'L=', res.L, 'reason=', res.reason)

    print('\nРаздел 4: заданная точность')
    accuracy_rows = []
    for name in ('f1_x', 'f2_minus_x', 'f3_square', 'f4_abs', 'f5_fourth', 'f6_plateau'):
        for eps in (1e-2, 1e-4, 1e-6):
            for method in ('grid', 'dichotomy', 'golden', 'fibonacci'):
                result = METHODS[method](FUNCTIONS[name], -2, 2, eps=eps)
                accuracy_rows.append(row_of(result, name, 'eps=' + str(eps)))
    save_csv('04_accuracy.csv', accuracy_rows)
    for r in accuracy_rows:
        if r['function'] == 'f3_square':
            print(r)
    for method in ('grid', 'dichotomy', 'golden', 'fibonacci'):
        subset = [r for r in accuracy_rows if r['method'] == method and r['function'] == 'f3_square']
        plot_lines([1e-2, 1e-4, 1e-6], {'Nf': [r['Nf'] for r in subset]},
                   '04_Nf_' + method + '.png', 'eps', 'Nf', logx=True)

    print('\nРаздел 4: постоянная функция и граничный минимум')
    special_rows = []
    for name in ('f0_constant', 'f_boundary'):
        for method in ('grid', 'dichotomy', 'golden', 'fibonacci'):
            res = METHODS[method](FUNCTIONS[name], -2, 2, eps=1e-4)
            special_rows.append(row_of(res, name, 'eps=1e-4'))
    save_csv('04_special_cases.csv', special_rows)

    print('\nРаздел 4: бюджеты 10, 20, 40')
    budget_rows = []
    for name in ('f3_square', 'f6_plateau'):
        for budget in (10, 20, 40):
            for method in ('grid', 'dichotomy', 'golden', 'fibonacci'):
                res = METHODS[method](FUNCTIONS[name], -2, 2, eps=1e-6, budget=budget)
                assert res.nf <= budget, (name, method, budget, res.nf)
                budget_rows.append(row_of(res, name, 'budget=' + str(budget)))
    save_csv('04_budgets.csv', budget_rows)
    for name in ('f3_square', 'f6_plateau'):
        data = {method: [r['Ex'] for r in budget_rows if r['function'] == name and r['method'] == method]
                for method in ('grid', 'dichotomy', 'golden', 'fibonacci')}
        plot_lines([10, 20, 40], data, '04_budget_Ex_' + name + '.png', 'Budget', 'Ex')

    print('\nРаздел 5: неунимодальная функция')
    def g(x):
        return min((x - 1.2) ** 2, (x + .8) ** 2 + .15)

    xs = [-2 + 4 * i / 1000 for i in range(1001)]
    plt.figure(figsize=(9, 5))
    plt.plot(xs, [g(x) for x in xs]); plt.axvline(1.2, ls='--', color='gray')
    plt.xlabel('x'); plt.ylabel('g(x)'); plt.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, '05_nonunimodal_function.png'), dpi=190); plt.close()
    nonuni_rows = []
    for a, b in ((-2, 2), (.5, 2)):
        for method in ('grid', 'dichotomy', 'golden', 'fibonacci'):
            res = METHODS[method](g, a, b, eps=1e-4)
            lost = next((h['k'] for h in res.history if not (h['new_a'] <= 1.2 <= h['new_b'])), None)
            rr = {'interval': f'[{a},{b}]', 'method': method,
                  'Nf': res.nf, 'L': res.L, 'x': res.x,
                  'Ex': abs(res.x - 1.2), 'Ef': res.fx,
                  'first_exclusion_step': lost, 'reason': res.reason}
            nonuni_rows.append(rr)
            if method != 'grid':
                save_csv('05_history_' + method + '_' + ('full' if a < 0 else 'right') + '.csv', res.history)
    save_csv('05_nonunimodal.csv', nonuni_rows)

    print('\nРаздел 6: масштабирование')
    scale_rows = []
    for name in ('f3_square', 'f5_fourth'):
        basef = FUNCTIONS[name]
        for A in (1e-12, 1.0, 1e12):
            for B in (0.0, 1e16):
                def scaled(x, A=A, B=B, basef=basef):
                    return A * basef(x) + B
                res = golden(scaled, -2, 2, eps=1e-6)
                ex, _ = metrics(res, name)
                ties = sum(h['fc'] == h['fd'] for h in res.history)
                scale_rows.append({'function': name, 'A': A, 'B': B,
                                   'x': res.x, 'L': res.L, 'Nf': res.nf,
                                   'Ex_for_original_f': ex, 'equal_comparisons': ties,
                                   'reason': res.reason})
    save_csv('06_scaling.csv', scale_rows)
    with localcontext() as ctx:
        ctx.prec = 80
        x = Decimal('0.371')
        y = Decimal('0.372')
        a = Decimal('1e-12')
        B = Decimal('1e16')
        dx = Decimal('0.37')
        print('80 digits comparison:', B + a * (x - dx) ** 2, B + a * (y - dx) ** 2)

    print('\nРаздел 7: метод Брента')
    brent_rows = []
    for name in ('f3_square', 'f4_abs', 'f5_fourth'):
        for eps in (1e-4, 1e-6):
            for method in ('golden', 'brent'):
                res = METHODS[method](FUNCTIONS[name], -2, 2, eps=eps)
                brent_rows.append(row_of(res, name, 'eps=' + str(eps)))
                if method == 'brent':
                    save_csv('07_brent_steps_' + name + '_' + str(eps) + '.csv', res.history)
    save_csv('07_brent_comparison.csv', brent_rows)
    for r in brent_rows:
        print(r['function'], r['method'], r['setting'], 'Nf=', r['Nf'], 'Ex=', r['Ex'], 'L=', r['L'], r['stop_reason'])
    print('\nГотово. В каталоге lab2_results находятся таблицы и графики.')


if __name__ == '__main__':
    main()
