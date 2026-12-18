import 'dart:convert';
import 'dart:math';
import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';

late SharedPreferences prefs;
final guest = <String, List<List<int>>>{};
final rnd = Random();

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  prefs = await SharedPreferences.getInstance();
  runApp(MaterialApp(
    debugShowCheckedModeBanner: false,
    theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
            seedColor: Colors.grey,
            dynamicSchemeVariant: DynamicSchemeVariant.monochrome)),
    home: const Home(),
  ));
}

class Game {
  final String id, name, rules;
  final List<String> options;
  final int Function(int u, int a) result; // 1 app, 0 empate, -1 usuario
  const Game(this.id, this.name, this.rules, this.options, this.result);
}

int ppt(int u, int a) => a == u ? 0 : (a == (u + 1) % 3 ? 1 : -1);
int pares(int u, int a) => (u + a) % 2 == 0 ? -1 : 1;
int moneda(int u, int a) => u == a ? 1 : -1;

const games = [
  Game('ppt', 'Piedra, papel o tijera', 'Elige tu jugada.', ['✊ Piedra', '✋ Papel', '✌️ Tijera'], ppt),
  Game('par', 'Pares o nones', 'Tú vas a pares. Muestra 1 o 2 dedos.', ['1 dedo', '2 dedos'], pares),
  Game('mon', 'Cara o sello', 'Elige en secreto. La app intenta adivinar.', ['Cara', 'Sello'], moneda),
];

const names = ['Tus favoritas', 'Tu última jugada', 'Tus 2 últimas', 'Última jugada de ambos', 'Red neuronal'];

int argmax(List<double> v) => v.indexOf(v.reduce(max));

/// Red neuronal: entradas = 3 últimas rondas, 10 neuronas ocultas.
class Net {
  final int n;
  late final List<List<double>> w1, w2;
  Net(this.n) {
    final r = Random(7);
    List<List<double>> m(int f, int c) =>
        List.generate(f, (_) => List.generate(c, (_) => r.nextDouble() - .5));
    w1 = m(10, 6 * n + 1);
    w2 = m(n, 11);
  }
  List<double> input(List<List<int>> h) {
    final x = List<double>.filled(6 * n + 1, 0);
    x[6 * n] = 1;
    for (var k = 0; k < 3 && k < h.length; k++) {
      final round = h[h.length - 1 - k];
      x[k * 2 * n + round[0]] = 1;
      x[k * 2 * n + n + round[1]] = 1;
    }
    return x;
  }
  List<double> hidden(List<double> x) => [
        for (final w in w1)
          (() {
            var s = 0.0;
            for (var i = 0; i < x.length; i++) {
              s += w[i] * x[i];
            }
            return 2 / (1 + exp(-2 * s)) - 1;
          })(),
        1.0
      ];
  List<double> output(List<double> h) {
    final z = [
      for (final w in w2) exp(List.generate(11, (i) => w[i] * h[i]).reduce((a, b) => a + b))
    ];
    final s = z.reduce((a, b) => a + b);
    return [for (final v in z) v / s];
  }
  void train(List<List<int>> past, int u) {
    final x = input(past), h = hidden(x), p = output(h);
    final err = [for (var k = 0; k < n; k++) p[k] - (k == u ? 1 : 0)];
    for (var j = 0; j < 10; j++) {
      var g = 0.0;
      for (var k = 0; k < n; k++) {
        g += err[k] * w2[k][j];
      }
      g *= 1 - h[j] * h[j];
      for (var i = 0; i < x.length; i++) {
        w1[j][i] -= .1 * g * x[i];
      }
    }
    for (var k = 0; k < n; k++) {
      for (var j = 0; j < 11; j++) {
        w2[k][j] -= .1 * err[k] * h[j];
      }
    }
  }
}

class Brain {
  final int n;
  final Net net;
  final hist = <List<int>>[];
  final tables = <String, List<double>>{};
  final score = List<double>.filled(5, 0);
  final hits = List<int>.filled(5, 0);
  Brain(this.n) : net = Net(n);

  List<String> keys() {
    final l = hist.length;
    return [
      'f',
      'a${l > 0 ? hist[l - 1][0] : ''}',
      'b${l > 1 ? '${hist[l - 2][0]}${hist[l - 1][0]}' : ''}',
      'c${l > 0 ? '${hist[l - 1][0]}${hist[l - 1][1]}' : ''}',
    ];
  }

  List<List<double>> predict() {
    final out = <List<double>>[];
    for (final k in keys()) {
      final c = tables[k] ?? List<double>.filled(n, 0);
      final s = c.reduce((a, b) => a + b) + .5 * n;
      out.add([for (final v in c) (v + .5) / s]);
    }
    out.add(net.output(net.hidden(net.input(hist))));
    return out;
  }

  void learn(int u, int a) {
    final p = predict();
    for (var i = 0; i < 5; i++) {
      score[i] = score[i] * .9 + p[i][u];
      if (p[i][u] == p[i].reduce(max) && p[i][u] > 1 / n + .001) hits[i]++;
    }
    for (final k in keys()) {
      final c = tables.putIfAbsent(k, () => List<double>.filled(n, 0));
      for (var i = 0; i < n; i++) {
        c[i] *= .95;
      }
      c[u] += 1;
    }
    net.train(hist, u);
    hist.add([u, a]);
  }
}

class Home extends StatefulWidget {
  const Home({super.key});
  @override
  State<Home> createState() => _HomeState();
}

class _HomeState extends State<Home> {
  String user = 'Invitado';

  Future<void> addUser() async {
    var text = '';
    final name = await showDialog<String>(
        context: context,
        builder: (c) => AlertDialog(
              title: const Text('Nombre del jugador'),
              content: TextField(autofocus: true, onChanged: (v) => text = v),
              actions: [TextButton(onPressed: () => Navigator.pop(c, text.trim()), child: const Text('Crear'))],
            ));
    if (name == null || name.isEmpty || name == 'Invitado') return;
    final list = {...?prefs.getStringList('users'), name}.toList();
    await prefs.setStringList('users', list);
    setState(() => user = name);
  }

  void open(Widget w) => Navigator.push(context, MaterialPageRoute(builder: (_) => w));

  @override
  Widget build(BuildContext context) {
    final users = ['Invitado', ...?prefs.getStringList('users')];
    return Scaffold(
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.all(20), children: [
          Center(child: ClipRRect(borderRadius: BorderRadius.circular(24), child: Image.asset('logo.png', height: 180))),
          const SizedBox(height: 20),
          const Text('¿Quién juega?'),
          Wrap(spacing: 8, children: [
            for (final u in users)
              ChoiceChip(
                  label: Text(u),
                  selected: u == user,
                  onSelected: (_) => setState(() {
                        if (u == 'Invitado') guest.clear();
                        user = u;
                      })),
            ActionChip(label: const Text('+ Nuevo'), onPressed: addUser),
          ]),
          const SizedBox(height: 16),
          for (final g in games)
            Card(child: ListTile(title: Text(g.name), trailing: const Icon(Icons.chevron_right), onTap: () => open(Play(g, user)))),
          Card(child: ListTile(title: const Text('¿Cómo aprende?'), trailing: const Icon(Icons.help_outline), onTap: () => open(const Help()))),
        ]),
      ),
    );
  }
}

class Play extends StatefulWidget {
  final Game game;
  final String user;
  const Play(this.game, this.user, {super.key});
  @override
  State<Play> createState() => _PlayState();
}

class _PlayState extends State<Play> {
  late Brain brain;
  String last = '';
  Game get g => widget.game;
  bool get isGuest => widget.user == 'Invitado';
  String get key => 'h_${g.id}_${widget.user}';

  @override
  void initState() {
    super.initState();
    brain = Brain(g.options.length);
    final saved = isGuest
        ? guest[key] ?? []
        : [for (final r in jsonDecode(prefs.getString(key) ?? '[]')) List<int>.from(r)];
    for (final r in saved) {
      brain.learn(r[0], r[1]);
    }
  }

  void save() {
    if (isGuest) {
      guest[key] = List.of(brain.hist);
    } else {
      prefs.setString(key, jsonEncode(brain.hist));
    }
  }

  void play(int u) {
    final n = brain.n;
    final best = argmax(brain.score);
    final p = brain.predict()[best];
    final young = brain.hist.length < 5;
    final ev = [
      for (var a = 0; a < n; a++)
        List.generate(n, (x) => p[x] * g.result(x, a)).reduce((s, v) => s + v)
    ];
    final top = ev.reduce(max);
    final choices = [for (var a = 0; a < n; a++) if (young || ev[a] > top - 1e-9) a];
    final a = choices[rnd.nextInt(choices.length)];
    double prob(int r) => [for (var x = 0; x < n; x++) if (g.result(x, a) == r) p[x]].fold(0.0, (s, v) => s + v);
    String pc(double v) => '${(v * 100).round()} %';
    final r = g.result(u, a);
    var text = 'Tú: ${g.options[u]}   App: ${g.options[a]}\n'
        '${r == 1 ? 'Gana la app' : r == -1 ? '¡Ganaste!' : 'Empate'}\n\n';
    text += young
        ? 'Todavía te estoy conociendo (juego al azar).'
        : 'Antes de que eligieras, estimaba:\n'
            '${[for (var x = 0; x < n; x++) '${g.options[x]} ${pc(p[x])}'].join(' · ')}\n'
            'Gana la app ${pc(prob(1))} · Empate ${pc(prob(0))} · Ganas tú ${pc(prob(-1))}\n'
            'Le hice caso a: ${names[best]}';
    setState(() {
      brain.learn(u, a);
      last = text;
    });
    save();
  }

  @override
  Widget build(BuildContext context) {
    final results = [for (final r in brain.hist) g.result(r[0], r[1])];
    final total = results.length;
    final curve = <double>[
      for (var i = 0; i < total; i++)
        (() {
          final w = results.sublist(max(0, i - 19), i + 1);
          return w.where((r) => r == 1).length / w.length;
        })()
    ];
    int count(int r) => results.where((x) => x == r).length;
    return Scaffold(
      appBar: AppBar(title: Text(g.name), actions: [
        IconButton(
            tooltip: 'Borrar aprendizaje',
            icon: const Icon(Icons.delete_outline),
            onPressed: () {
              setState(() {
                brain = Brain(g.options.length);
                last = '';
              });
              save();
            })
      ]),
      body: ListView(padding: const EdgeInsets.all(16), children: [
        Text('${widget.user} · ${g.rules}'),
        const SizedBox(height: 12),
        Wrap(alignment: WrapAlignment.center, spacing: 8, children: [
          for (var i = 0; i < g.options.length; i++)
            FilledButton.tonal(onPressed: () => play(i), child: Text(g.options[i]))
        ]),
        Card(child: Padding(padding: const EdgeInsets.all(12), child: Text(last.isEmpty ? 'Juega para empezar.' : last))),
        Text('Marcador: tú ${count(-1)} · app ${count(1)} · empates ${count(0)}'),
        const SizedBox(height: 16),
        const Text('Aprendizaje: % ganado por la app (últimas 20). Línea fina = suerte.'),
        SizedBox(height: 160, child: CustomPaint(painter: Chart(curve, g.options.length == 3 ? 1 / 3 : .5))),
        const SizedBox(height: 16),
        const Text('¿Qué método te adivina mejor? (% de aciertos)'),
        for (var i = 0; i < 5; i++) ...[
          Text('${names[i]}: ${total == 0 ? 0 : (brain.hits[i] * 100 / total).round()} %'),
          LinearProgressIndicator(value: total == 0 ? 0 : brain.hits[i] / total, minHeight: 8),
          const SizedBox(height: 6),
        ],
      ]),
    );
  }
}

class Chart extends CustomPainter {
  final List<double> data;
  final double chance;
  Chart(this.data, this.chance);
  @override
  void paint(Canvas c, Size s) {
    final p = Paint()
      ..style = PaintingStyle.stroke
      ..color = Colors.grey;
    c.drawRect(Offset.zero & s, p);
    final y = s.height * (1 - chance);
    c.drawLine(Offset(0, y), Offset(s.width, y), p);
    if (data.length < 2) return;
    final path = Path();
    for (var i = 0; i < data.length; i++) {
      final x = s.width * i / (data.length - 1), v = s.height * (1 - data[i]);
      i == 0 ? path.moveTo(x, v) : path.lineTo(x, v);
    }
    c.drawPath(path, p
      ..color = Colors.black87
      ..strokeWidth = 2.5);
  }
  @override
  bool shouldRepaint(Chart old) => true;
}

class Help extends StatelessWidget {
  const Help({super.key});
  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('¿Cómo aprende?')),
        body: ListView(padding: const EdgeInsets.all(20), children: const [
          Text('Las personas no jugamos realmente al azar: repetimos patrones.\n\n'
              'En cada ronda, cinco métodos intentan adivinar tu próxima jugada antes de que la hagas:\n\n'
              '1. Tus favoritas: qué eliges más.\n'
              '2. Tu última jugada: qué sueles hacer después de ella.\n'
              '3. Tus 2 últimas: secuencias un poco más largas.\n'
              '4. Última jugada de ambos: cómo reaccionas a lo que pasó.\n'
              '5. Red neuronal: mira las 3 últimas rondas y ajusta sus conexiones después de cada jugada.\n\n'
              'La app le hace caso al que mejor ha estimado últimamente y elige la respuesta que más le conviene.\n\n'
              'Las primeras 5 rondas juega al azar. Si tú juegas totalmente al azar, a la larga no podrá ganarte más que la suerte.\n\n'
              'Todo queda en tu teléfono. Lo del Invitado no se guarda.'),
        ]),
      );
}
