# Greenfield Rewrite – Entwicklungs- und Abnahmeprozess

Dieses Dokument regelt ausschließlich den Ablauf der Neuimplementierung. [requirements.md](requirements.md) definiert die fachlichen Anforderungen und Zielarchitektur, [AGENTS.md](../AGENTS.md) die dauerhaften Projektregeln. Der Prozess ist modell- und harnessunabhängig.

**Ziel:** Die einfachste vollständige, verständliche und wissenschaftlich korrekte Implementierung. Keine festen Zeilenbudgets und kein Vergleich mit der bisherigen Codebase.

Die Neuimplementierung wird aus den abgestimmten Anforderungen und den bereits abgenommenen neuen Modulen abgeleitet. Alten Code auch über die Git-Historie nur nach ausdrücklicher Freigabe lesen oder übernehmen. Historische Forschungsartefakte gemäß requirements.md erhalten; keine Legacy-Infrastruktur auf Verdacht.

## 1. Startprüfung

Vor der ersten Modulplanung, ohne Dateiänderungen:

1. AGENTS.md, requirements.md und dieses Dokument lesen. Aktuellen Branch, Git-Status, vorhandene Projektdateien und Python-/uv-Umgebung prüfen. Keine erneute umfassende Repository-Analyse.
2. Alle installierten Skills (insbesondere unter `~/.agents/skills/`) inventarisieren und mit der tatsächlich verfügbaren nativen Skill-Liste abgleichen. Je Skill die Erreichbarkeit und Lesbarkeit seiner `SKILL.md` prüfen. Bei den benötigten Skills auch die tatsächliche Abrufbarkeit der Anweisungen nachweisen.
3. Kompakt berichten: Skill, native Discovery, Lesbarkeit, geprüfte Aktivierung, ggf. manueller Fallback oder Einschränkung. Vorhandene Verzeichnisse allein sind kein Aktivierungsnachweis.
4. Bei einem notwendigen, weder nativ noch manuell abrufbaren Skill anhalten und nachfragen. Fehlende optionale Skills dokumentieren. Manuelles Lesen ist als Fallback erlaubt. Keine eigenständige Installation oder Änderung von Skills.

Den Preflight einmal pro Setup durchführen; nach relevanten Änderungen oder in einer neuen Sitzung bei Bedarf den Zugriff erneut prüfen. Nicht alle Skill-Inhalte dauerhaft laden. Pro Phase nur die benötigten Skills tatsächlich lesen und anwenden.

## 2. Empfohlene Modulfolge

Die Reihenfolge darf bei begründetem fachlichem Bedarf nach Freigabe angepasst werden. Die IDs verweisen auf requirements.md. Ein Häkchen bedeutet persönliche Abnahme, nicht nur fertigen Code.

- [x] 1. Minimaler Projektaufbau und Event Logs (A, EL, QA)
- [x] 2. Pattern Injection (PI)
- [x] 3. Chart Rendering und Annotationen (CR)
- [x] 4. Dataset Management und Hugging Face (DS, HI)
- [x] 5. Gradio Review Dashboard (RV, DS)
- [x] Nachtrag zu 4 und 5 (CR, DS, RV). Unabhängige Editoren und gemeinsame Review-Datei implementiert. Lokaler WebKit-Durchlauf mit synthetischen Pointer-Ereignissen bis zur Speicherung und zum erneuten Laden geprüft. Persönlich abgenommen.
- [x] 6. Gemeinsame Bild- und Vorhersageschnittstellen (MT-01 bis MT-03)
- [x] 7. Evaluation und Baselines (EV)
- [x] Gemeinsamer Nachtrag zu 4 bis 7 (DS, RV, MT, EV, EX). Lokale Generierung und inkrementeller Upload, bedarfsgerechtes HF-Review mit Git-Persistierung, splitweise Daten- und Review-Referenzen, gemeinsame Sample-Vorbereitung und bildfreie erneute Evaluation. Findings des unabhängigen Reviews korrigiert. Upload und Review wurden manuell geprüft. Offline-Zugriff, selektive Bildvorbereitung, historische Referenzen und erneute Evaluation wurden mit dem privaten HF-Testrepository, isolierten synthetischen Git-Reviews und synthetischen Predictions geprüft. Validation, Test und splitübergreifende Integrität sind durch automatisierte Tests abgedeckt. Persönlich abgenommen.
- [ ] 8. DINOv3 (DI, MT, HW, lokale EX-Anforderungen). Frozen Backbone, CNN-Head, Training, Validierung, Inferenz sowie lokale Run-Artefakte, Checkpoints und Experimentkonfigurationen.
  - Vier-Klassen-Implementierung abgeschlossen, sämtliche Review-Findings behoben. Unabhängiges Review **PASS WITH CONDITIONS**. 338 automatisierte Tests bestanden.
  - Hugging-Face-Modellzugriff und Dataset-Lesezugriff erfolgreich verifiziert. Ein lokaler Hardware-Smoke-Test für vier Klassen wurde vorbereitet.
  - Hardware-Verifikation und persönliche Abnahme erfolgen nach Integration von Workload Change.
- [x] Workload Change – Nachtrag I zu 2 bis 5 (PI, CR, DS, RV). Fünf Klassen, Injection und natürliche Workload-Vorschläge, visuelle Validierung, Bounding Boxes sowie Dataset- und Review-Integration implementiert. Fachliche Definition einschließlich gradueller Änderungen, bestehende Erkennung und dokumentierte methodische Grenzen persönlich abgenommen.
- [x] Workload Change – Nachtrag II zu 6 bis 8 (MT, EV, DI, EX). Fünf-Klassen-Standard in den gemeinsamen Modellverträgen, der Evaluation und DINOv3 lokal auf CPU geprüft. Unabhängiges Review **PASS WITH CONDITIONS** ohne funktionale Integrationsfehler. Die Testauflage ist erfüllt. Regressionstests prüfen, dass Inferenz und Resume Checkpoints mit vier oder umsortierten Klassen auch bei unveränderter Tensorform ablehnen. Persönlich abgenommen.
- [ ] Hardware-Verifikation und Abschluss von Modul 8 (HW-04). Neuer Smoke-Test-Datensatz nach dem Fünf-Klassen-Standard. Erster Smoke-Test mit gepinntem ViT-H+/16 auf dem Mac Studio mit MPS, FP32, 2400 × 1200 Pixeln und drei tatsächlichen Optimizer-Updates. Anschließend persönliche Abnahme von Modul 8.
- [ ] Nachtrag zu 8: DINOv3 Feature-Cache (DI-05). Laufzeitmessung nach kurzem Baseline-Lauf und Implementierung des versionierten lokalen SSD-Caches gemäß DI-05, spätestens vor den Hyperparameterstudien am CNN-Head.
- [x] 9a. Implementierung von Qwen und Fine-Tuning auf Apple Silicon (QW, MT, lokale EX-Anforderungen). Gemeinsame backendunabhängige Qwen-Funktionen und nativer MLX-VLM-Pfad für Training, Validierung und Inferenz.
  - Implementiert mit optionalem `mlx-vlm[train]==0.8.6` für Apple Silicon. Python 3.13 und Lockfile geprüft. Lokale Läufe und Artefakte verwenden die gemeinsamen Sample-, Prediction- und Evaluationsverträge.
  - Erstes unabhängiges Review **FAIL**. Sieben Findings korrigiert: tokenbasierte Akkumulation, Abbruch bei Ressourcenfehlern, native Dtype-Provenance und Adaptervertrag, Vergleich gegen eingefrorene Evaluationsdaten, gemeinsame Epochenartefakte, striktes JSON und präzisierte Box-Regeln im Basis-Prompt v2.
  - `make check`: 403 Tests bestanden. Die drei dort übersprungenen nativen MLX-Tests waren in der bestehenden MLX-Umgebung mit synthetischen CPU-Arrays erfolgreich. Offline-Lockfile-Prüfung, `git diff --check`, Simplicity Gate und Self-Review abgeschlossen.
  - Erneutes unabhängiges Review **PASS WITH CONDITIONS**. Beide P2-Findings korrigiert: Temporal Gaps im lokalen Kontext einschließlich eindeutig erkennbarer Ausschnitte am Plotrand (Basis-Prompt v3) und `ENOBUFS` als systemischer Ressourcenfehler.
  - P2-Validierung mit `make check`: 405 Tests bestanden, drei optionale native MLX-Tests übersprungen. Offline-Lockfile-Prüfung, `git diff --check` und Self-Review abgeschlossen.
  - Implementierung nach dem unabhängigen Review und der Korrektur beider P2-Findings persönlich abgenommen.
- [ ] Hardware-Verifikation für Modul 9a (HW-04), zurückgestellt. Ausstehend sind die gepinnten Bedingungen Qwen3.5-9B mit nativen 4 Bit und mit BF16 sowie Qwen3.8-27B mit nativen 4 Bit. Auf Apple Silicon sind Modell und Processor bei der vorgesehenen Bildauflösung, endlicher Loss und tatsächliche Adapter-Updates, Adapter-Reload, Resume, generative Inferenz, Laufzeit und maximaler Speicherbedarf zu prüfen. Den zusätzlichen Speicherbedarf der vorbereiteten Microbatches eines Akkumulationsfensters berücksichtigen. Modelldownloads und Hardwareläufe erfordern eine separate Freigabe.
- [x] 9b. Qwen und Fine-Tuning auf CUDA (QW, MT, HW, lokale EX-Anforderungen). Nativer Transformers-/PEFT-/TRL-Pfad unter Wiederverwendung der gemeinsamen fachlichen Qwen-Funktionen.
  - Implementiert für ein einzelnes CUDA-Gerät mit BF16-LoRA und BitsAndBytes-NF4-QLoRA mit Double Quantization. Gemeinsamer Basis-Prompt v3, Sample-, Prediction-, Evaluations- und Run-Verträge. Native Bildraster und Chat-Templates, JSON und Abschluss-Token im Assistant-Loss, expliziter Abbruch bei zu langen Sequenzen und systemischen Inferenzfehlern.
  - Nativer SFTTrainer mit tokenbasierter Akkumulation, AdamW, Constant-/Cosine-Scheduler und Gradient Checkpointing. Generative Auswertung des vollständigen Validation-Splits mit ungerundetem Instance Macro-F1@0.50, frühestem Best bei Gleichstand und atomarer Veröffentlichung von Best (PEFT) und Last (Trainer-Zustand). Native Wiederaufnahme, Zero-/Few-Shot und gepaarte Adapter-on/off-Inferenz.
  - Lokale native CPU-Tests mit synthetischem Qwen-Modell prüfen beide TRL-Chat-Templates, Inferenz, Adapter-Reload und den numerischen Update-Vergleich für ungleich lange Ziele, volle Fenster und Restfenster. Resume stimmt im Test exakt mit dem durchgehenden Lauf überein. Early Stopping, Step-Limit und systemischer Fehlerabbruch sind abgedeckt.
  - Erstes unabhängiges Review **FAIL**. Sechs Findings korrigiert. Der CUDA-Pfad erfasst Trainings-Dtypes nach SFTTrainer-Initialisierung, prüft native Safetensors-Dtypes und dokumentiert Lade-Dtypes separat. Ein nicht unterstütztes Chart-Seitenverhältnis ergibt eine ungültige Prediction mit Chart-ID. Systemische Fehler brechen den Lauf ab. Die Rohantwort enthält Abschluss-Tokens.
  - Native CPU-Verhaltenstests vergleichen pro Akkumulationsfenster die tatsächlich verarbeiteten Chart-IDs und Adaptergradienten einschließlich Restfenstern. Resume mit Dropout, Cosine-Scheduler und bereits beanspruchter Patience reproduziert Lernratenverlauf, Stoppschritt und Endzustand. Best-Reload reproduziert die gespeicherten Adapterwerte. MLX und CUDA schreiben die gemeinsamen Epochenartefakte über dieselbe Funktion.
  - Nach Korrektur `make check` mit 416 bestandenen Tests und drei übersprungenen optionalen MLX-Tests. Diese drei nativen CPU-Tests bestanden separat in der bestehenden MLX-Umgebung. `uv lock --check --offline`, `git diff --check`, Simplicity Gate und Self-Review bestanden. Bestehende Abhängigkeitsauflösung unverändert.
  - Erneutes unabhängiges Review **PASS WITH CONDITIONS**. Beide P3-Findings korrigiert. Der Best-Reload-Test vergleicht deterministische Logits desselben Charts unmittelbar vor dem Speichern und nach dem Laden. Die Dokumentation ordnet `loaded_adapter_tensors` dem ersten PEFT-Load vor der TRL-Initialisierung zu. Der bestehende Trainingsvertrag wird nach der SFTTrainer-Initialisierung erfasst und nach dem nativen Trainer-Reload erneut geprüft.
  - P3-Validierung in der Implementierungsumgebung mit sieben bestandenen nativen CPU-Tests für den CUDA-Pfad und `make check` mit 416 bestandenen Tests und drei übersprungenen optionalen MLX-Tests. `uv lock --check --offline`, `git diff --check` und Self-Review abgeschlossen. Die unabhängige Ausführung der nativen CPU-Tests steht aufgrund der Sandbox-Einschränkungen noch aus.
  - Implementierung nach dem erneuten unabhängigen Review und der Korrektur beider P3-Findings persönlich abgenommen und abgeschlossen.
- [ ] Hardware-Verifikation für Modul 9b (HW-04), zurückgestellt und **unverified**. Ausstehend sind Qwen3.5-9B mit BF16 und NF4 sowie Qwen3.8-27B mit NF4 bei gepinnter Modellrevision. Auf NVIDIA-Hardware Modell/Processor und die CUDA-/BitsAndBytes-Schnittstellen bei Zielauflösung prüfen, einschließlich endlichem Loss, Adapter-Updates bei eingefrorenem Backbone, Reload, Resume, generativer Inferenz, Laufzeit und VRAM-Spitze. Modelldownloads und Hardwareläufe erfordern eine separate Freigabe.
- [ ] 10. Weights & Biases (EX). Integration des gemeinsamen privaten W&B-Projekts, Tracking, Run-Verknüpfungen, Artifact-Upload und Wiederverwendung veröffentlichter Checkpoints.
- [ ] 11. End-to-End-Abnahme (alle MUST-Anforderungen, HI, QA)

Die beiden Workload-Change-Nachträge werden separat geplant, implementiert, verifiziert und persönlich abgenommen. Änderungen an bereits abgenommenen Modulen bleiben auf die betroffenen fachlichen Verträge und Integrationspunkte beschränkt. Beide Nachträge erfordern vollständige Regressionstests. Die wissenschaftliche Datengenerierung und das Reviewing beginnen neu mit fünf Klassen. Die obsoleten lokalen Cluster- und Smoke-Test-Datasets wurden entfernt. Ihre Generierungskonfigurationen, die Raw-Logs und Modellgewichte bleiben verfügbar.

Evaluation erfolgt vor dem Modelltraining, damit die Validierungsmetrik für die Checkpoint-Auswahl verfügbar ist.

Lokale Experimentkonfigurationen, kollisionsfreie Run-Verzeichnisse, effektive Konfigurationen, Trainingsmetriken und Checkpoints werden bereits in den jeweiligen Trainingsmodulen gemäß EX implementiert. Alle fachlichen Trainings-, Inferenz- und Evaluationspfade müssen unabhängig von W&B nutzbar sein. Modul 10 ergänzt die Remote-Integration, ohne diese Pfade grundlegend umzubauen.

Der Feature-Cache ist ein separater Meilenstein und keine Voraussetzung für die erste Abnahme des DINOv3-Trainingspfads. Die Implementierung erfolgt gemäß DI-05.

Module 9a und 9b werden separat geplant, implementiert, verifiziert und persönlich abgenommen. Nicht verfügbare Hardware oder nicht verifizierte Modell-/Backend-Kombinationen ausdrücklich dokumentieren und gemäß den Abnahmeregeln behandeln.

## 3. Wiederholbarer Modulzyklus

### A. Entwurf und Simplicity Gate – vor der Implementierung

Lies die relevanten Anforderungen und prüfe die Schnittstellen der bereits abgenommenen Module. Erstelle einen kompakten Modulauftrag:

- Modul, Requirement-IDs und fachlicher Umfang.
- Einfachste ausreichende Lösung: Kernfunktionen, Eingaben/Ausgaben, Datenfluss und benötigte Dateien.
- Geeignete Bibliotheksfunktionen und Begründung tatsächlich benötigter Abstraktionen.
- Überprüfbare Akzeptanzkriterien und passende Verhaltenstests.
- Offene Entscheidungen, nachweisbare technische Grenzen und ggf. notwendige Abweichungen.

Hinterfrage den Entwurf auf vermeidbare Komplexität (Abschnitt 4), bevor Code entsteht. Nutze `grilling` bei echten Unklarheiten; verifiziere relevante Bibliotheks-/Hardware-Annahmen. Keine vollständigen internen APIs oder spekulativen Erweiterungen entwerfen.

**Anhalten und persönliche Freigabe des Modulauftrags abwarten.**

### B. Implementierung

- Ausschließlich das freigegebene Modul in kleinen, unabhängig überprüfbaren Funktionseinheiten umsetzen. Innerhalb des Moduls selbstständig vorgehen; keine Einzelgenehmigung für jede Funktion.
- TDD für fachliche Algorithmen und Datenverträge: Verhaltenstest formulieren, sinnvollen Fehlschlag prüfen, minimal implementieren, Test bestehen lassen und vereinfachen. Für übrige Funktionalität gezielte Verhaltenstests.
- Relevante Tests zwischen den Funktionseinheiten ausführen. Kleine reversible Details selbst entscheiden.
- Fachliche Änderungen, zusätzliche Abhängigkeiten, wesentliche Architekturänderungen oder zusätzliche Infrastruktur vor Umsetzung freigeben lassen. Bei Ressourcenbedarf und externen Aktionen die Projektregeln und Freigabegrenzen beachten.
- Keine zusätzlichen Agenten, Swarms oder Orchestrierungsengine ohne Freigabe. Bestehende Änderungen und Daten schützen; keine eigenmächtigen Git-Commits, Pushes oder destruktiven Aktionen.

### C. Simplification Pass und Selbstreview – nach der Implementierung

Prüfe den tatsächlichen Code, die Tests und den aktuellen Diff, nicht nur den eigenen Ergebnisbericht.

1. Unnötige Abstraktionen, Wrapper, Duplikate, veraltete Helfer, Sonderfälle, Konfigurationsparameter und persistierte Zwischenstände entfernen. Einfachere Bibliothekslösungen und direkte Kontrollflüsse erneut prüfen.
2. Fachliche und wissenschaftliche Korrektheit, Datenverträge und relevante Randfälle gegen die Anforderungen prüfen. Tests sollen Verhalten statt Implementierungsdetails absichern.
3. Konkrete Probleme mit einfacher, korrekter Lösung beheben. Bei wissenschaftlich kritischer Logik, komplexen Änderungen oder begründeten Zweifeln ein unabhängiges Review vorschlagen; nur nach Freigabe durchführen.
4. Relevante Tests nach jeder Korrektur wiederholen. Keine neuen Anforderungen aus bloßen Review-Vorschlägen ableiten.

### D. Deterministische Validierung

Vor der Modulabnahme ausführen (aus dem Repository, mit der Projektumgebung):

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest <relevante-testpfade>
```

Den pytest-Platzhalter durch die tatsächlichen Testpfade ersetzen. `make check` kann die direkten Befehle ersetzen, sofern es dieselben nicht-mutierenden Prüfungen und die erforderlichen Tests ausführt. Formatierungskorrekturen bei Bedarf separat durchführen. Fehler gezielt beheben, erneut prüfen; bei echten Blockern anhalten.

Integrationstests, große Downloads, reale Hardwaretests und längere Trainingsläufe separat behandeln. Nicht ausgeführte Prüfungen und nicht verifizierte Fähigkeiten ausdrücklich melden, niemals als bestanden markieren.

### E. Abschlussbericht und persönliche Abnahme

Kompakt im Chat berichten: implementierte Funktionen/Requirement-IDs, betroffene Dateien, durchgeführte Vereinfachungen, verbleibende notwendige Komplexität, tatsächliche Testergebnisse und offene Punkte.

Abnahmekriterien für jedes Modul:

- Freigegebener Umfang und fachliche Akzeptanzkriterien erfüllt.
- Simplicity Gate, Simplification Pass und Selbstreview durchgeführt; keine konkret vermeidbare wesentliche Komplexität.
- Relevante Skills angewandt und deterministische Prüfungen bestanden. Fehlende Nachweise oder Abweichungen müssen ausdrücklich akzeptiert werden.
- Ein ggf. vereinbartes unabhängiges Review abgeschlossen; relevante Findings behoben bzw. ausdrücklich akzeptiert.
- Persönliche Freigabe erhalten.

**Anhalten.** Erst nach der persönlichen Abnahme das Modul in Abschnitt 2 abhaken und mit der Planung des nächsten Moduls beginnen. Keine weiteren Statusdateien oder verpflichtenden Changelogs pro Teilschritt.

## 4. Verbindliche Regeln gegen Overengineering

Jede zusätzliche Funktion, Klasse, Abstraktion, Konfiguration, Abhängigkeit oder persistierte Datenstruktur muss ein konkretes gegenwärtiges Problem lösen oder zur Erfüllung einer Anforderung notwendig sein.

- Funktionsorientiert, einfache Dataclasses und notwendige Framework-Klassen; direkte Daten- und Kontrollflüsse.
- Keine spekulativen Features, generischen Frameworks, Factories, Registries oder Vorbereitung späterer Module ohne unmittelbaren Bedarf.
- Keine Wrapper, die lediglich Parameter weiterreichen; geeignete native Bibliotheksfunktionen statt eigener Infrastruktur.
- Keine redundanten Datenmodelle, Validierungen, Konfigurationen oder Zwischenstände. Fachliche Grenzen und notwendige Sicherheits- und Integritätsprüfungen erhalten.
- Keine unnötige Verschachtelung, versteckter Zustand oder undurchsichtige Kurzschreibweisen. Kleine Wiederholung ist besser als eine verfrühte Abstraktion.
- Komplexität qualitativ nach Verantwortung der Module, Abhängigkeiten, Datenformaten, Zuständen, Parametern und eigener Infrastruktur beurteilen. Keine Code-Golf-Optimierung, keine Entfernung notwendiger Tests oder Domänenlogik.

## 5. Skills je Entwicklungsphase

Die folgenden Skills gezielt für die jeweilige Aufgabe anwenden; nicht nur auflisten. Die zum konkreten Auftrag benötigten Skills sind Voraussetzung, die bedarfsabhängigen optional.

| Phase | Skills |
|---|---|
| Entwurf | `codebase-design`, `principle-model-the-domain` |
| Simplicity Gate und Simplification Pass | `principle-subtract-before-you-add`, `principle-minimize-reader-load`; bei fraglicher Prämisse `principle-attack-the-premise` |
| Umsetzung | `principle-sequence-verifiable-units`; `tdd` für fachliche Algorithmen und Datenverträge |
| Datenverträge und Schnittstellen | `principle-boundary-discipline`, `principle-type-system-discipline` |
| Review und Testqualität | `code-review`, `principle-test-behavior-not-implementation` |
| Bedarfsabhängig | `grilling` für offene Entscheidungen, `diagnosing-bugs` für Fehler, `blast-radius` für Auswirkungen, `unslop` ausschließlich für Prosa und Dokumentation |

## 6. Gesamtabnahme

Die Neuimplementierung ist abgeschlossen, wenn alle Module einschließlich der Nachträge persönlich abgenommen und sämtliche übergreifenden Abnahmekriterien aus requirements.md erfüllt sind.

Zur Gesamtabnahme gehören:

- Vollständige lokale Testsuite und nicht-mutierende Ruff-Prüfungen.
- End-to-End-Pipeline von Dataset-Vorbereitung über Training und Inferenz bis zur Evaluation.
- Erforderliche Hardware- und Backend-Verifikation gemäß HW, DI und QW.
- Korrekte Validierung, Checkpoint-Selektion, Checkpoint-Wiederverwendung und Trainingsfortsetzung gemäß MT und EV.
- Unabhängige Runs derselben Experimentkonfiguration ohne Überschreiben bestehender Artefakte.
- Nachvollziehbare Experimentkonfigurationen, Datenrevisionen und Run-Verknüpfungen.
- Funktionsfähige lokale Trainings- und Evaluationspfade bei deaktiviertem oder offline betriebenem W&B-Tracking.
- Autorisierter Online-Test der gemeinsamen W&B-Integration einschließlich Upload und erneutem Laden wissenschaftlich relevanter Artefakte gemäß EX.
- Ausschließlich lokale Speicherung der Feature-Caches und keine redundante Veröffentlichung von Basisgewichten oder HF-Daten.

Nicht ausgeführte Prüfungen, nicht verifizierte Hardwarebedingungen und verbleibende Einschränkungen ausdrücklich dokumentieren und freigeben lassen.

Nach Abschluss gilt dieses Dokument als historische Prozessinformation; Anforderungen und dauerhafte Projektregeln bleiben in ihren jeweiligen Dokumenten.
