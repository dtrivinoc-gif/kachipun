import 'dart:convert';
import 'dart:math';
import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';

late SharedPreferences prefs;
final guest = <String, List<List<int>>>{};
final rnd = Random();

// Configuración (se guarda en shared_preferences)
final themeMode = ValueNotifier<int>(0); // 0 blanco, 1 gris, 2 negro
bool soundOn = true;
bool learnInline = false;
final player = AudioPlayer();

int cl(int v, int lo, int hi) => v < lo ? lo : (v > hi ? hi : v);
double cl01(double v) => v < 0 ? 0 : (v > 1 ? 1 : v);
String pct(double v) => '${(v * 100).round()} %';
int argmax(List<double> v) => v.indexOf(v.reduce(max));

ThemeData buildTheme(int t) {
  final dark = t == 2;
  final bg = [Colors.white, const Color(0xFFD9D9D9), Colors.black][t];
  final fg = dark ? Colors.white : Colors.black;
  return ThemeData(
    fontFamily: 'serif',
    colorScheme: ColorScheme.fromSeed(
        seedColor: Colors.grey,
        brightness: dark ? Brightness.dark : Brightness.light,
        dynamicSchemeVariant: DynamicSchemeVariant.monochrome),
    scaffoldBackgroundColor: bg,
    appBarTheme: AppBarTheme(backgroundColor: bg, foregroundColor: fg, elevation: 0),
  );
}

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  prefs = await SharedPreferences.getInstance();
  themeMode.value = prefs.getInt('theme') ?? 0;
  soundOn = prefs.getBool('sound') ?? true;
  learnInline = prefs.getBool('inline') ?? false;
  runApp(ValueListenableBuilder<int>(
    valueListenable: themeMode,
    builder: (_, t, __) => MaterialApp(
      title: 'Ka shi pun',
      debugShowCheckedModeBanner: false,
      theme: buildTheme(t),
      home: const Home(),
    ),
  ));
}

// ───────────────────────── Juegos de opciones ─────────────────────────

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
  Game('ppt', 'Piedra, papel o tijera', 'Elige tu jugada.', ['Piedra', 'Papel', 'Tijera'], ppt),
  Game('par', 'Pares o nones', 'Tú vas a pares. Muestra 1 o 2 dedos.', ['1 dedo', '2 dedos'], pares),
  Game('mon', 'Cara o sello', 'Elige en secreto. La app intenta adivinar.', ['Cara', 'Sello'], moneda),
];

String symId(Game g, int i) => '${g.id}$i';

const names = ['Tus favoritas', 'Tu última jugada', 'Tus 2 últimas', 'Última jugada de ambos', 'Red neuronal'];

// ───────────────────────── Aprendizaje (ML) ─────────────────────────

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

// ───────────────────────── Juego: adivinar el número ─────────────────────────

const nnames = ['Tus números favoritos', 'Tu intento anterior', 'Tus saltos', 'Tus 2 últimos intentos', 'Red neuronal'];

/// Aprende cómo adivinas tú. Para límites grandes agrupa los números en
/// B zonas (máximo 20); con límites chicos cada número es su propia zona.
class NumBrain {
  final int N, B;
  final Net net;
  final hist = <List<int>>[]; // [tu número, número de la app]
  final bins = <List<int>>[]; // lo mismo, pero en zonas
  final conf = <double>[]; // probabilidad que el mejor método daba a tu jugada
  final tables = <String, List<double>>{};
  late final List<double> jumps;
  final score = List<double>.filled(5, 0);
  final hits = List<int>.filled(5, 0);

  NumBrain(this.N)
      : B = min(N, 20),
        net = Net(min(N, 20)) {
    jumps = List<double>.filled(2 * B - 1, 0);
  }

  int bin(int x) => (x - 1) * B ~/ N;
  int lo(int b) => (b * N + B - 1) ~/ B + 1;
  int hi(int b) => ((b + 1) * N + B - 1) ~/ B;
  String zona(int b) => lo(b) == hi(b) ? '${lo(b)}' : '${lo(b)} a ${hi(b)}';

  List<double> norm(List<double> c) {
    final s = c.reduce((a, b) => a + b) + .5 * c.length;
    return [for (final v in c) (v + .5) / s];
  }

  List<String> keys() {
    final l = bins.length;
    return [
      'f',
      'a${l > 0 ? bins[l - 1][0] : ''}',
      'b${l > 1 ? '${bins[l - 2][0]}-${bins[l - 1][0]}' : ''}',
    ];
  }

  List<List<double>> predict() {
    final k = keys();
    List<double> tab(String key) => norm(tables[key] ?? List<double>.filled(B, 0));
    final out = <List<double>>[tab(k[0]), tab(k[1])];
    if (bins.isEmpty) {
      out.add(List<double>.filled(B, 1 / B));
    } else {
      final prev = bins.last[0];
      final w = [for (var x = 0; x < B; x++) jumps[x - prev + B - 1] + .5];
      final s = w.reduce((a, b) => a + b);
      out.add([for (final v in w) v / s]);
    }
    out.add(tab(k[2]));
    out.add(net.output(net.hidden(net.input(bins))));
    return out;
  }

  /// Número secreto de la app: de una zona con la probabilidad más baja.
  int pick(List<double> p) {
    final m = p.reduce(min);
    final c = [for (var i = 0; i < B; i++) if (p[i] <= m + 1e-9) i];
    final b = c[rnd.nextInt(c.length)];
    return lo(b) + rnd.nextInt(hi(b) - lo(b) + 1);
  }

  void learn(int u, int a) {
    final ub = bin(u), ab = bin(a);
    final p = predict();
    conf.add(p[argmax(score)][ub]);
    for (var i = 0; i < 5; i++) {
      score[i] = score[i] * .9 + p[i][ub];
      if (p[i][ub] == p[i].reduce(max) && p[i][ub] > 1 / B + .001) hits[i]++;
    }
    for (final k in keys()) {
      final c = tables.putIfAbsent(k, () => List<double>.filled(B, 0));
      for (var i = 0; i < B; i++) {
        c[i] *= .95;
      }
      c[ub] += 1;
    }
    if (bins.isNotEmpty) {
      for (var i = 0; i < jumps.length; i++) {
        jumps[i] *= .95;
      }
      jumps[ub - bins.last[0] + B - 1] += 1;
    }
    net.train(bins, ub);
    bins.add([ub, ab]);
    hist.add([u, a]);
  }
}

// ───────────────────────── Datos para las gráficas ─────────────────────────

class LearnData {
  final String title;
  final List<double> curve;
  final double chance, maxY;
  final List<String> labels;
  final List<int> hits;
  final int total;
  LearnData(this.title, this.curve, this.chance, this.maxY, this.labels, this.hits, this.total);
}

// ───────────────────────── Pantallas ─────────────────────────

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
          Align(
              alignment: Alignment.centerRight,
              child: IconButton(
                  tooltip: 'Configuración',
                  icon: const Icon(Icons.settings_outlined),
                  onPressed: () => open(const Ajustes()))),
          Center(child: ClipRRect(borderRadius: BorderRadius.circular(24), child: Image.asset('logo.png', height: 160))),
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
            ListTile(
                contentPadding: EdgeInsets.zero,
                title: Text(g.name),
                trailing: const Icon(Icons.chevron_right),
                onTap: () => open(Play(g, user))),
          ListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Adivina el número'),
              trailing: const Icon(Icons.chevron_right),
              onTap: () => open(NumPlay(user))),
          ListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('¿Cómo aprende?'),
              trailing: const Icon(Icons.help_outline),
              onTap: () => open(const Help())),
        ]),
      ),
    );
  }
}

class Ajustes extends StatefulWidget {
  const Ajustes({super.key});
  @override
  State<Ajustes> createState() => _AjustesState();
}

class _AjustesState extends State<Ajustes> {
  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('Configuración')),
        body: ListView(padding: const EdgeInsets.all(20), children: [
          const Text('Tema'),
          const SizedBox(height: 8),
          SegmentedButton<int>(
            segments: const [
              ButtonSegment(value: 0, label: Text('Blanco')),
              ButtonSegment(value: 1, label: Text('Gris')),
              ButtonSegment(value: 2, label: Text('Negro')),
            ],
            selected: {themeMode.value},
            onSelectionChanged: (s) {
              themeMode.value = s.first;
              prefs.setInt('theme', s.first);
              setState(() {});
            },
          ),
          const SizedBox(height: 12),
          SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Sonido'),
              value: soundOn,
              onChanged: (v) {
                soundOn = v;
                prefs.setBool('sound', v);
                setState(() {});
              }),
          SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text('Ver aprendizaje en la ventana del juego'),
              subtitle: const Text('Aparece como panel plegable debajo del juego.'),
              value: learnInline,
              onChanged: (v) {
                learnInline = v;
                prefs.setBool('inline', v);
                setState(() {});
              }),
        ]),
      );
}

void playSound(int r) {
  if (!soundOn || r == 0) return;
  try {
    player.play(AssetSource(r == -1 ? 'win.wav' : 'lose.wav')).catchError((_) {});
  } catch (_) {}
}

Future<int?> askNumber(BuildContext context, String title, int initial) {
  final ctl = TextEditingController(text: '$initial');
  return showDialog<int>(
      context: context,
      builder: (c) => AlertDialog(
            title: Text(title),
            content: TextField(controller: ctl, autofocus: true, keyboardType: TextInputType.number),
            actions: [
              TextButton(onPressed: () => Navigator.pop(c, int.tryParse(ctl.text.trim())), child: const Text('Aceptar'))
            ],
          ));
}

/// Misma estructura para todos los juegos: tablilla de la app arriba,
/// información al medio y mis tablillas abajo.
Widget gameLayout({
  required Widget header,
  required Widget top,
  required List<Widget> middle,
  required Widget bottom,
}) =>
    Padding(
      padding: const EdgeInsets.all(16),
      child: Column(children: [
        header,
        const SizedBox(height: 8),
        top,
        const SizedBox(height: 8),
        Expanded(child: ListView(children: middle)),
        bottom,
      ]),
    );

class Play extends StatefulWidget {
  final Game game;
  final String user;
  const Play(this.game, this.user, {super.key});
  @override
  State<Play> createState() => _PlayState();
}

class _PlayState extends State<Play> {
  late Brain brain;
  String verdict = '', detail = '';
  int? mine, appPick;
  bool shown = false;
  int rondaId = 0;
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
    final r = g.result(u, a);
    final vtxt = r == 1 ? 'Gana la app' : r == -1 ? '¡Ganaste!' : 'Empate';
    final dtxt = young
        ? 'Todavía te estoy conociendo (juego al azar).'
        : 'Antes de que eligieras, estimaba:\n'
            '${[for (var x = 0; x < n; x++) '${g.options[x]} ${pct(p[x])}'].join(' · ')}\n'
            'Gana la app ${pct(prob(1))} · Empate ${pct(prob(0))} · Ganas tú ${pct(prob(-1))}\n'
            'Le hice caso a: ${names[best]}';
    final id = ++rondaId;
    setState(() {
      brain.learn(u, a);
      mine = u;
      appPick = a;
      shown = true;
      verdict = vtxt;
      detail = dtxt;
    });
    save();
    playSound(r);
    Future.delayed(const Duration(milliseconds: 1800), () {
      if (mounted && id == rondaId) setState(() => shown = false);
    });
  }

  LearnData data() {
    final results = [for (final r in brain.hist) g.result(r[0], r[1])];
    final curve = <double>[
      for (var i = 0; i < results.length; i++)
        (() {
          final w = results.sublist(max(0, i - 19), i + 1);
          return w.where((r) => r == 1).length / w.length;
        })()
    ];
    return LearnData('Victorias de la app (últimas 20)', curve,
        g.options.length == 3 ? 1 / 3 : .5, 1, names, brain.hits, results.length);
  }

  @override
  Widget build(BuildContext context) {
    final results = [for (final r in brain.hist) g.result(r[0], r[1])];
    int count(int r) => results.where((x) => x == r).length;
    return Scaffold(
      appBar: AppBar(title: Text(g.name), actions: [
        if (!learnInline)
          IconButton(
              tooltip: 'Ver aprendizaje',
              icon: const Icon(Icons.show_chart),
              onPressed: () => Navigator.push(
                  context, MaterialPageRoute(builder: (_) => Aprendizaje(g.name, data())))),
        IconButton(
            tooltip: 'Borrar aprendizaje',
            icon: const Icon(Icons.delete_outline),
            onPressed: () {
              setState(() {
                brain = Brain(g.options.length);
                verdict = '';
                detail = '';
                shown = false;
                rondaId++;
              });
              save();
            })
      ]),
      body: SafeArea(
        child: gameLayout(
          header: Align(
              alignment: Alignment.centerLeft,
              child: Text('${widget.user} · ${g.rules}', style: const TextStyle(fontSize: 12))),
          top: Tablet(
              height: 120,
              child: shown && appPick != null
                  ? Sym(symId(g, appPick!), 64)
                  : const Text('?', style: TextStyle(fontSize: 32, color: Colors.grey))),
          middle: [
            const SizedBox(height: 8),
            Text(verdict.isEmpty ? 'Elige una tablilla para empezar.' : verdict,
                style: const TextStyle(fontSize: 20)),
            if (detail.isNotEmpty) Text(detail, style: const TextStyle(fontSize: 12)),
            const SizedBox(height: 8),
            Text('Marcador: tú ${count(-1)} · app ${count(1)} · empates ${count(0)}'),
            if (learnInline)
              ExpansionTile(
                  tilePadding: EdgeInsets.zero,
                  shape: const Border(),
                  collapsedShape: const Border(),
                  title: const Text('Aprendizaje'),
                  children: [Padding(padding: const EdgeInsets.only(bottom: 12), child: LearnPanel(data()))]),
          ],
          bottom: Row(children: [
          
