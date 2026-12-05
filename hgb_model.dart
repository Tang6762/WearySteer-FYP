// Pure-Dart evaluator for the exported WearySteer tree model (wearysteer_hgb.json).
// Usage:
//   final model = HgbModel.fromJson(await rootBundle.loadString('assets/wearysteer_hgb.json'));
//   final p = model.predictProba(x);   // x: List<double> in model.features order; use double.nan for invisible features
//   final drowsyProb = p.last;         // binary: P(drowsy)
// Unit-test it against test_vectors.json (expected probabilities, null = NaN).
import 'dart:convert';
import 'dart:math' as math;

class _Tree {
  final List<int> f, l, r, m;
  final List<double> t, v;
  _Tree(this.f, this.t, this.l, this.r, this.m, this.v);

  double eval(List<double> x) {
    var n = 0;
    while (f[n] >= 0) {
      final xv = x[f[n]];
      if (xv.isNaN) {
        n = m[n] == 1 ? l[n] : r[n];
      } else {
        n = xv <= t[n] ? l[n] : r[n];
      }
    }
    return v[n];
  }
}

class HgbModel {
  final List<String> features;
  final List<int> classes;
  final List<double> baseline;
  final List<List<_Tree>> trees; // [class output][iteration]
  final List<String> zBaseFeatures;
  final Map<String, double> zStdFloor;

  HgbModel._(this.features, this.classes, this.baseline, this.trees, this.zBaseFeatures, this.zStdFloor);

  factory HgbModel.fromJson(String source) {
    final j = jsonDecode(source) as Map<String, dynamic>;
    List<int> ints(dynamic a) => (a as List).map((e) => (e as num).toInt()).toList();
    List<double> dbls(dynamic a) => (a as List).map((e) => (e as num).toDouble()).toList();
    final trees = (j['trees'] as List)
        .map((cls) => (cls as List)
            .map((t) => _Tree(ints(t['f']), dbls(t['t']), ints(t['l']), ints(t['r']), ints(t['m']), dbls(t['v'])))
            .toList())
        .toList();
    final floors = (j['z_std_floor'] as Map<String, dynamic>? ?? {})
        .map((k, v) => MapEntry(k, (v as num).toDouble()));
    return HgbModel._(
      (j['features'] as List).cast<String>(),
      ints(j['classes']),
      dbls(j['baseline']),
      trees,
      (j['z_base_features'] as List).cast<String>(),
      floors,
    );
  }

  /// Class probabilities in the order of [classes]. Binary: [P(alert), P(drowsy)].
  List<double> predictProba(List<double> x) {
    assert(x.length == features.length);
    final raw = List<double>.generate(trees.length, (c) {
      var s = baseline[c];
      for (final t in trees[c]) {
        s += t.eval(x);
      }
      return s;
    });
    if (raw.length == 1) {
      final p1 = 1.0 / (1.0 + math.exp(-raw[0]));
      return [1.0 - p1, p1];
    }
    final mx = raw.reduce(math.max);
    final e = raw.map((v) => math.exp(v - mx)).toList();
    final sum = e.reduce((a, b) => a + b);
    return e.map((v) => v / sum).toList();
  }

  /// Per-person normalisation used for the *_z features: (x - mu) / max(sd, floor).
  double zScore(String baseFeature, double x, double mu, double sd) {
    final den = math.max(sd, zStdFloor[baseFeature] ?? 0.0);
    return den == 0.0 ? double.nan : (x - mu) / den;
  }
}
