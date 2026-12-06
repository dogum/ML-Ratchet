// LawFinder in the browser: the released one-line laws, evaluated exactly as models/lawfinder/lawfinder.py does
// (_ev on the expression tree), plus each law's textbook rival with its dev-fitted constant. No network, no DOM.
// Parity cases: site/public/instruments/lawfinder/reference.json (models/lawfinder/web/export_instrument.py).

export type Node = [string, ...unknown[]];

export interface VarInfo { label: string; symbol: string; unit: string; range: [number, number] }
export interface Law {
  id: string; title: string; platform: string; vars: string[]; var_info: Record<string, VarInfo>;
  target: { name: string; label: string; symbol: string; unit?: string };
  rung: string; text: string; tree: Node; consts: number[]; sigma: number; sigma_sim: number;
  textbook: { form: string; const: number | number[] | Record<string, number>; label: string };
  xdef: string; xlog: string[]; yrange: [number, number]; reading: string;
}
export interface RosTable { groups: string[]; rep: Record<string, string>; r0: Record<string, number>; W: number[]; M: number[]; ros: Record<string, number[][]> }
export interface LawsMeta { version: string; released: string; laws: Law[]; ros: RosTable }
export interface Row { law: number; id: string; x: Record<string, number>; truth: number; textbook_exam: number }

/** _ev: the same operators and guards as numpy (NaN where the law is undefined). */
export function evalTree(t: Node, X: number[], c: number[]): number {
  const k = t[0];
  if (k === 'x') return X[t[1] as number];
  if (k === 'c') return c[t[1] as number];
  const a = evalTree(t[1] as Node, X, c);
  switch (k) {
    case '+': return a + evalTree(t[2] as Node, X, c);
    case '-': return a - evalTree(t[2] as Node, X, c);
    case '*': return a * evalTree(t[2] as Node, X, c);
    case '/': return a / evalTree(t[2] as Node, X, c);
    case '^': { const b = evalTree(t[2] as Node, X, c); return a > 0 ? Math.abs(a) ** b : NaN; }
    case 'exp': return Math.exp(Math.min(50, Math.max(-50, a)));
    case 'log': return a > 0 ? Math.log(Math.abs(a) + 1e-300) : NaN;
    case 'sqrt': return a >= 0 ? Math.sqrt(Math.abs(a)) : NaN;
    case 'inv': return 1 / a;
    case 'sq': return a * a;
  }
  throw new Error(`lawfinder: unknown operator ${k}`);
}

export function predict(law: Law, x: Record<string, number>): number {
  return evalTree(law.tree, law.vars.map((v) => x[v]), law.consts);
}

/** Inputs outside the range the simulator bank spanned (the law extrapolates there). */
export function outOfRange(law: Law, x: Record<string, number>): string[] {
  return law.vars.filter((v) => { const [lo, hi] = law.var_info[v].range; return !(x[v] >= lo && x[v] <= hi); });
}

/** Rothermel head rate of spread (m/min) of the fuel group nearest R0, bilinear in wind (m/s) and 100-h moisture (%). */
export function ros(T: RosTable, r0: number, w: number, m: number): number {
  let g = T.groups[0];
  for (const q of T.groups) if (Math.abs(T.r0[q] - r0) < Math.abs(T.r0[g] - r0)) g = q;
  const fi = (arr: number[], v: number): [number, number] => {
    const d = arr[1] - arr[0];
    const k = Math.max(0, Math.min(arr.length - 2, Math.floor((v - arr[0]) / d)));
    return [k, Math.max(0, Math.min(1, (v - arr[k]) / d))];
  };
  const [i, a] = fi(T.W, w), [j, b] = fi(T.M, m), R = T.ros[g];
  return (1 - a) * ((1 - b) * R[i][j] + b * R[i][j + 1]) + a * ((1 - b) * R[i + 1][j] + b * R[i + 1][j + 1]);
}

/** The textbook rival with its dev-fitted constant (lawfinder.py _TEXTBOOK; the fire rival via the ROS table). */
export function textbook(law: Law, x: Record<string, number>, T: RosTable): number {
  const t = law.textbook;
  switch (t.form) {
    case 'budyko_fu': { const w = t.const as number; return (1 + x.phi ** w) ** (1 / w) - x.phi; }
    case 'k_times_demand': return (t.const as number) * x.D;
    case 'swing_ramp': return ((t.const as number) * x.L ** 2) / x.E;
    case 'rothermel_x_perimeter': return Math.log10((t.const as number) * ros(T, x.R0, x.W, x.M) * x.P * 1.44 + 0.0081);
    case 'degree_day_signature': { const c = t.const as number[]; return c[0] + c[1] * x.H + c[2] * x.C; }
    case 'road_load': {
      const eta = t.const as Record<string, number>;
      const m = x.M * 1e3;
      const rho = 101325.0 / (287.05 * (x.T + 273.15));
      const roll = (m * 9.81 * x.R) / 1e3;
      const w = Math.max(roll + 0.5 * rho * x.D * x.v ** 2 + m * x.K + (m * 9.81 * x.G) / 100, 0.05 * roll) / 1e3;
      return w / (x.e > 0.5 ? eta.EV : x.h > 0.5 ? eta.HEV : eta.ICE);
    }
  }
  return NaN;
}

/** The parity test's perturbed variant: every continuous input 10 % of the way to the top of its declared range. */
export function nudge(law: Law, x: Record<string, number>): Record<string, number> {
  const out = { ...x };
  for (const v of law.vars) {
    if (v === 'h' || v === 'e' || v === 'R0') continue;
    out[v] = x[v] + 0.1 * (law.var_info[v].range[1] - x[v]);
  }
  return out;
}
