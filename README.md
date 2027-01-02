# pitwall-bot

Control-policy bots for [PITWALL](https://github.com/siddharthahiremath/pitwall), a bot-racing game with a physics-based `drive(state) -> dict` / `setup(ctx) -> levels` API (targeting API v3).

This repo contains the bot source and a benchmark harness (`tools/bench.py`) — not the game/server itself.

## Bots

**Upload `bots/time_optimal_v3.py`**: it is the fastest of the bots here in every solo test, dry, wet and in qualifying.

### `bots/time_optimal_v3.py` — minimum-time line, exact-model tracking, simulated traffic decisions (Jan 1 2027)

- **Line and car**: when it loads (it stops itself after 2.3 s; the game restarts a bot that is silent for 3 s) it finds a rough line that minimises lap time under a model of the game's own physics, using the kerbs, picks the fastest legal setup for that track, then refines the line for that car. It keeps improving the line during the race for the real wind, road grip, tyres and wetness.
- **Driving**: predicts the car one control tick ahead with the game's equations and follows the line at 98.5 % of the grip that is really there. Slowest corner on technical/12: 87 → 123 km/h; on Classic: 134 → 168 km/h.
- **Battery, tyres, stops**: spends battery where a joule saves most time; plans all remaining stops together from the most worn wheel, and follows the forecast when rain is about. In the 24-hour race it takes fuel for one stint at a time.
- **Safety net**: if the driving code fails, a simple careful stand-in drives the car, and what was learnt survives a restart in mid-race.
- **Traffic**: learns where each rival drives and how fast, and simulates a few dozen paths 3.6 s ahead among them: racing lines made for one side of the road, lanes, smooth ways round a car, and ways back to the line. It leaves its line only when a car on it really costs time, and takes the inside on the way to the first corner. A car that is still behind has to look out for us: the bot keeps its line instead of making room for a follower that brakes later. A touch is priced closer to what it really costs, and behind a slower car it follows at the distance its brakes allow, plus half a second to react. Recovers from knocks, spins and being pinned to a wall.
- **Qualifying**: the session starts on mediums, so one flat-out lap, in for softs, then runs of an out lap, one flat-out lap and an in lap. The out lap sets the tyres up for the lap that counts: gentle where a flat-out lap overheats them on that track that day, hard where it leaves them cold. A lap that is 0.7 s down on our best is given up for new tyres.

**Right of way update (Jan 1 2027).** In races the cars gave places to cars that were behind them: in the site's feed of one race start, ten cars that were 4-12 m behind one of ours were ahead of it 1.5-3 s later. Two-car tests with the fastest rival bot starting just behind showed why. The path chooser pictures every other car on rails and makes ours the one that has to keep clear. A car that follows closely and brakes later is then pictured inside or through ours at the next turn-in, so every path costs a crash, the one we are on included. The bot left its line and its speed plan, took the bend 10 m/s slower (a second lost to one follower at the first bend of one track) and so let the follower through.

- *A car behind has to look out for us.* While the bot stays on the path it is on, a car whose nose is less than 2 m past our tail is not pictured running into us or through us. It counts again once it has drawn level, 2 m or more to one side, and every other path is judged as before.
- *Two cars*, the fastest rival starting 7-20 m behind, 50 starts on nine tracks: 0.73 s lost over two laps instead of 1.46 s, passed in 27 starts instead of 35, no contact the game counts. Behind it with three other bots (24 starts): never passed by two of them, once by the third. Passing slower cars (96 runs: 2.45 s lost against 2.48 s, the same knocks, passed back a little less often): unchanged.
- *Full fields* (8 race days run twice with the rule swapped between teams, 12 of our cars among 22: race time +0.06 +- 0.30 %, places +0.65 +- 0.66, knocks and penalties unchanged within the error. The gain is real car against car and too small to measure over a whole race).
- *Tried and dropped.* The same rule up to "nearly level" (4.1 m): no better than 2 m on equal tyres, and in full fields half a knock more per team and race (-0.51 +- 0.25 over 8 race days run twice) for no gain in time or places; it turns in on cars that are half alongside, and one light touch, under the 3 m/s the game counts, put both cars off the road. Covering the inside before the braking point: the inside lane is too slow (1.6 s lost, held 1 start of 24). Letting a faster car that is alongside go by at once: nothing gained in defence, 1.5-2.4 s lost in two of six passes of a slower car. Two more side lines that leave only one car's width free at an edge: 1.5 s a lap slower than the racing line against 5 s for the half-road lines, but no gain in 26 duels, and the chooser moved onto one in the entry of a fast kink at a cost of 17 m/s.

**Track limits and wet kerbs update (Dec 31 2026, evening).** In a race on the site the two cars were caught nine times with all four wheels over the white line (5 s each), at least four of them at the exit of one fast bend. Twelve copies of the bot on a copy of that track did the same, 39 times in 514 laps and nearly always at that exit, while a car alone never did. Two faults in the speed plan were behind it:

- *A car far ahead in the next slow corner.* The speed limit for following a car assumed our car could only brake as hard as the bend it is in allows. A car 50-190 m ahead that had already slowed for the hairpin after a fast bend therefore gave a limit 10-20 m/s under our own plan: the bot braked in mid-bend, gave up steering for it and slid 0.4-0.6 m over the line at the exit. A car is now left out of the limit while our own speed plan, followed step by step, never comes within 16 m of where that car will be, it is more than 0.6 s ahead, and it does at least 90 % of the speed we plan for its place.
- *Wet kerbs counted twice.* Once the line had been planned anew in the rain, its kerb factor already held the water, and the live speed plan took the water off a second time: kerbs at 0.6 of the road's grip instead of 0.8. Kerbed corner exits were driven up to 20 % too slowly in the rain, and whenever the car came back to its line (after a stop, after a pass) the plan dropped by 10 m/s in mid-bend: brakes, steering given up, over the line. The factor is now brought from the wetness the line was planned for to the wetness of the moment. A wet kerb under the car also no longer counts against the grip of the road ahead.
- *Slipstream.* On a straight, a car close behind another of its own speed stays in the tow instead of pulling out beside it.
- *The car for the 24-hour race* has tyre care 9 instead of 4: 0.4-1.0 % a lap faster in the rain (longer stints), level in the dry.

| Test | Before | Now |
|---|---|---|
| 12 cars on the copied site track, 18 min, dry: times over the line per 100 laps | 6.5 (13 in 199 laps) | **1.0-1.5** (2 in 199, 3 in 198) |
| The same track, 6 new cars and 6 old in one race, 45 min | 14 in 258 laps, 62.23 s a lap all in | **1** in 258, 62.02 s |
| Mixed field, the far-car change on against off: 8 race days run twice with three other bots (22 cars, 50 laps, five kinds of generated track) | off | on: 0.25 +- 0.10 % **slower**, 4.5 against 3.5 contacts per car, 1.8 against 1.4 times over the line per 100 laps |
| The same mixed field on the copied site track (4 race days run twice, 20 laps) | off | on: 0.15 +- 0.31 % faster (no difference shown), 4.2 against 5.7 times over the line per 100 laps, 2.6 against 2.0 contacts per car |
| Heavy rain, 6 new cars and 6 without the wet-kerb fix, 27-30 min on each of three tracks: median lap | 67.60 / 64.98 / 73.87 s | **66.16 / 64.04 / 73.13 s** (2.1, 1.4 and 1.0 % faster); times over the line 7 -> 4 |
| Alone in the rain, 12 laps on the mixed track (wet-kerb fix only) | 845 s | 839 s |
| One car catching one other, 48 runs: time lost against driving alone | 1.92 s | **1.54 s** (0.37 +- 0.25 less); 41 -> 29 s to get past |
| 4 hours with rain and two restarts of the bot, two cars | | 239 laps each, no penalty, no error |
| Tyre care 9 against 4, dry, 90 min on three tracks (s a lap, stops counted) | 61.92 / 56.67 / 54.19 | 61.89 / 56.56 / 54.21 |

In the dry the wet-kerb fix changes nothing (lap times equal to the last digit). **The far-car change is a trade, not a plain gain.** It pays where the cars ahead are as fast as ours, which is what the site race looked like (our cars ran within 60 m of another car on most laps, and were over the line at the rate the copied track shows with the change off). Among slower bots that are being lapped it costs a little: the car arrives closer behind them and touches them more often, about one more contact per car per race. `OWN_PLAN = 0` near the top of the file switches it off and leaves everything else as it is. What is left with it on: in a field of our own cars about one car per 100 laps still runs wide (first-lap crowds, dirty air met in mid-bend); in the mixed field on the copied site track it was still four per 100 laps.

**24-hour race update (Dec 31 2026, game version `48b58c6`).** The 24 Hours of Pitwalls (midnight to midnight Pacific on Jan 1 2027, 20x points, no qualifying) adds fuel: a 110 kg tank, 0.34 kg per km, 8 kg/s at a stop, and a dry tank costs 30 s and a tow. A new upload takes each car over at its next pit stop, so the bot can still be changed during the race. What is new in the bot:

- *Fuel for one stint.* Fuel only slows the car where the engine is the limit, and a stop lasts as long as the fuel takes to pour, so the least fuel that lasts the stint is the fastest. The bot asks for the laps planned for the next stint plus 1.2 laps (`fuel_load`), and the stint plans, dry and wet, never go past the fuel on board.
- *Two cars, one box.* When both cars of a team would reach the box within 9 s of each other, the second one stops a lap early, once; from then on they are a lap apart.
- *A stand-in driver.* An error anywhere in `drive()` no longer leaves the car to the game's brake. For a single tick the last controls are repeated; after that a simple, careful driver takes the car round, stops for tyres and fuel, and hands back as soon as the fault is gone.
- *Restarts.* What was learnt about tyre wear is kept in `state["mem"]`, and a process that starts in mid-race (server restart, new upload) no longer takes the wear already on the tyres for its own doing.
- *Water ahead.* The speed plan takes the grip of each piece of road from the water lying there, by cell and lane, not from the water under the car.

| Rehearsal with the game's own race director, fuel on | Result |
|---|---|
| Full 24 hours, two cars, mixed track, rain in 35 % of the laps | 1,424 laps each, 199 and 197 stops, no penalty, never out of fuel, 3-5 kg left at the flag, memory flat at 86-89 MB, 0.5-0.7 ms a tick |
| Full 24 hours, two cars, technical track, rain in 83 % of the laps | 1,367 and 1,365 laps, 288 and 289 stops, no penalty, never out of fuel |
| One hour, 12 cars: 6 new against 6 of the version before | every new car ahead of every old one, 62-63 laps against 61, median lap 54.5 s against 55.3 s (1.5 %) |
| Bot restarted twice in mid-race | stints of 10-11 laps straight through both restarts (before the fix: 2-lap stints and an extra stop) |
| An error thrown every 400 ticks through a whole rehearsal | no penalty, no laps lost |
| The stand-in driver alone from 200 s on | no crash, 0-1 track-limit warnings in 30 laps, laps of about 80 s dry and 105 s wet against 55 s |
| Start with 6 kg of fuel | stops in time, no tow |

Wet stints are as long as the tyres allow: on intermediates the most worn wheel reaches 75 % wear, where grip falls away, after 3 laps on the technical track and 4 on the mixed one, and the plan runs right up to it. Two-tyre stops, brake balance, gentler driving and full wets in their place were checked and do not pay.

**Following and passing update (Dec 31 2026).** Three faults in how the bot pictured the car ahead, found in traces of single passes:

- *Dirty air*: a wake runs straight back from a car, so in a bend the car behind is beside it. The bot assumed 56-67 % of full dirty air through corners where the game gave 0-13 %, and slowed for it. The speed plan now works out the wake at every node from where the cars ahead will be (it matches the real wake with a correlation of 0.94), and trial paths get the tow and the dirty air they would really have.
- *Bends*: other cars' progress was counted along the centreline at their speed, so a car on the inside of a tight bend looked about 10 % slower than it was. Our own line then looked blocked and the bot dropped back or jumped to a slow lane (11 m behind became 98 m in one corner).
- *Straights*: in the first laps a car ahead was expected to slow to 80-86 % of our speed on the straights (its pace in the bends, or its speed there on the standing-start lap). Error of its predicted place 1.5 s on, lap 1 straights: 8.0 m -> 2.7 m.

| Test | Before | Now |
|---|---|---|
| One car catching one other: 144 runs on 6 tracks, cars 8 % and 4 % slower in the corners and equal on the straights, caught on lap 1 or later. Time lost against driving alone | 3.52 s | **2.62 s** (0.90 +- 0.44 less) |
| Same runs: not past by the end | 15 of 144 | **7 of 144** |
| Same runs: light contacts per run | 0.03 | 0.06 |
| Whole race days, 12 laps, 22 cars, each run twice with the settings of our six teams swapped (seeds 5800-5815, 96 team comparisons): race time | | **no measurable change**: bends -0.07 +- 0.18 %, straights +0.26 +- 0.19 %, dirty air and tow +0.08 +- 0.19 % |
| Alone, qualifying, rain (6 tracks each) | | the same (-0.09 %, +0.04 %, +0.02 %) |

So it gets past a single car sooner and is not measurably different in a pack; the bend change brings slightly more light contact (0.3 +- 0.2 more knocks per car in a 12-lap race, no extra damage or penalties). Tried and left out: staying in the tow on straights (-0.14 +- 0.18 % in race days), moving into the tow of a car on another line (4.6 s lost per pass against 2.8), following a close rival at its own speed place by place (quicker past close cars, slower past slow ones), softer recovery after a knock (-0.35 +- 0.29 %).

**Qualifying update (Dec 30 2026, evening).** On the site the fastest lap was about a second off the best bot's. Most of that was tyre temperature: softs give their best within 8 degC of 86 degC, and the old out lap (75 % of the grip) brought them to the line at 98 degC on a warm day, 117 degC by the end of the lap. The out lap now steers the hottest wheel to a temperature chosen from what the first flat-out lap of the session did to the tyres. Second fault: a car that wanted to pit while in a lane beside another car drove past the pit entry and lost a lap (also possible in a race). Measured through the game's own race director with the air temperature drawn per session as on the site (16-31 degC), against the version before (`7b26fa1`) in the traffic and race-day rows, and against the old out lap (same file, old settings) in the single-car rows:

| Test | Result |
|---|---|
| One car alone, best lap, 16 tracks of all types (seeds 3800-3815) | **0.08 +- 0.04 s** faster; technical +0.63, +0.20, +0.09 s, street +0.22, +0.12, 0.00 s, the ten others within +-0.12 s |
| One car alone, fixed gentle out lap, 12 tracks (seeds 3500-3511) | technical and street: 0.23 to 1.92 s faster (mean 0.87 s, most on the warmest days); mixed and flowing: 0.03 s slower, which is why it adapts |
| Qualifying among 11 cars, 16 sessions of 900 s (seeds 3900-3915): four new, four old, three of loganoe's | best lap **0.28 % +- 0.11** faster (0.14 s), ahead in 12 of 16; mean place 3.7 against 5.5; laps spoiled by traffic 23 % against 31 % |
| Whole race days: 900 s of qualifying, grid, 12-lap race, 22 cars (seeds 3600-3607): four teams each of new and old, three of loganoe's | grid place of the first car 4.5 against 5.2 of 11; mean finish 9.1 against 9.7, best car of the team 5.7 against 7.0; 5 wins against 3; no errors, no rejected controls |

Costs: the gentle out lap takes 20-35 s longer, so there are fewer flying laps (3.6 against 4.2), and a slow car is run into more often (0.30 contacts per car and session against 0.14, most of them loganoe's bot from behind). Racing alone the bot drives exactly as before. Not kept after testing: pacing the out laps by the time left (0.02 % +- 0.05), holding a gap to the car ahead before the lap, a bigger battery for the qualifying car (no better over the race day), using less grip in the race to keep the tyres cool (costs 0.3-0.9 s a lap for 2 degC).

**Pit-exit fix (Dec 30 2026, late).** A car leaving the pits appears in the middle of the road at the end of the lane and cannot be touched for 2 s. The bot ignored such cars and ran into them at 60-115 km/h the moment they turned solid (4-5 of the 20 contacts in the traffic test above). It now counts such a car as soon as it will be solid before we are through it. Qualifying among 11 cars, 15 sessions, same field as above (seeds 3900-3914): those contacts 5 -> 0, best lap 0.35 % +- 0.18 ahead of the version of the morning (0.28 before the fix). 12 race days of 20 laps with the fix on and off in the same races (seeds 4200-4211, 16 of our cars and 6 of loganoe's in each): race time 0.07 % +- 0.21 better, knocks per car 2.9 -> 2.5, no errors, no warnings. Alone, in the rain and in qualifying alone it drives as before. Tried and dropped: counting faster cars from further behind on the out lap (contacts 0.22 -> 0.20 per car and session, 16 sessions), and warming cold tyres with bursts of braking on the out lap (10-20 degC warmer at the line, lap time the same within 0.02 s on 14 tracks: on the fast tracks where tyres stay cold the lap hardly depends on grip).

**Race-day fixes (Dec 30 2026).** On the site one bot process runs a whole race day: qualifying, where only each team's first car drives, then a wait on the grid of unknown length, then the race, with one pit box for the team's two cars. Run that way here (the game's own race director, 22 cars, the live tyre model), the version before lost its first car at the lights in 10 of 24 race days. The game lifts that car from where qualifying ended onto the grid; the bot went on looking for its line where the car had been, decided it was facing the wrong way and turned round. Both cars also reversed for two thirds of the wait on the grid, which cost up to 1.5 s at the lights. 18 race days of 30 laps, fixed and unfixed teams in the same races among other people's bots (seeds 2720-2737):

| Our cars | Bad starts | First lap against the field's median | Mean finishing place |
|---|---|---|---|
| As before, first car | 10 of 24 | +116 s | 11.7 |
| As before, second car | 2 of 24 | +5.7 s | 7.8 |
| Fixed, both cars | 1 of 132 | +1.3 to +2.8 s | 5.6 to 7.5 |

Each of the two fixes is worth 1.7-2.0 % +- 0.7 of race time. Damage is now repaired at every stop (6 s per unit of damage, against about 9 s a lap for carrying it). Five full race days after that (900 s of qualifying, 50 laps, seeds 2780-2784): no errors, every one of our ten cars finished, four wins of five. Alone the bot drives exactly as before.

**Second overtaking update against the version before it (Dec 29 2026, game version `50a1b3f`).** 22 cars, 5 laps unless noted, standing start, grid places swapped between races, 26 tracks never used before. Race time including penalties:

| Races | Faster by | Faster on | Knocks per car | Track-limit hits per car |
|---|---|---|---|---|
| Both versions in the same race, three teams each (seeds 740-751, 24 races) | **1.07 % +- 0.34** | 9 of 12 | 1.64 -> 1.23 | 0.70 -> 0.52 |
| One version at a time among other people's bots (seeds 752-759, 16 races each) | **2.00 % +- 0.27** | 8 of 8 | 2.64 -> 1.28 | 1.05 -> 0.53 |
| 50 laps, both versions in the same race, three teams each (seeds 765-770, 12 races) | **0.92 % +- 0.30** | 6 of 6 | 8.54 -> 5.89 | 4.29 -> 2.58 |

About two thirds of the second result is made on the first lap, so expect less over a long race. Over 50 laps, by track: street 2.3 %, technical 0.9 % and 0.7 %, mixed 0.8 %, flowing 0.7 %, power 0.1 %. Alone it is as fast as before: qualifying +0.03 % +- 0.05, dry laps +0.06 % +- 0.06, rain +0.06 % +- 0.12, over 6 tracks (two runs each).

**First overtaking update against the version before that (Dec 29 2026, game version `50a1b3f`).** Full 22-car field, 10 laps, standing start, three teams of each version in the same races, grid places swapped between races, 24 tracks never used before (seeds 713-736). Race time including penalties:

| Tracks | Faster by | Faster on |
|---|---|---|
| Seeds 713-724 (also used to choose between two builds) | 0.49 % +- 0.24 | 8 of 12 |
| Seeds 725-736 (only used to check the choice) | **0.96 % +- 0.30** | 9 of 12 |

By type, both sets together: power 0.9 %, flowing 0.9 %, mixed 0.7 %, technical 0.7 %, street 0.5 %. Per car and race: contacts 1.20 -> 0.98, track-limit hits 1.33 -> 1.16. It gets past only slightly more often: one against one it passes within 30 seconds in 57 % of 496 duels, was 54 % (+2.4 +- 1.5). Most of the gain is from fewer knocks. Alone, in the rain and in qualifying it is as fast as before. Only 10-lap races were run, not 50.

**The version of Dec 27 against the one before it (game version `50a1b3f`).** Full 22-car field, 50 laps, standing start: three teams of each version in the same races, with one team each of loganoe's bot, `optimal_line_v3`, `neural_net_v3` and two of the game's own examples; every race run twice with the grid places swapped. Race time including penalties, on tracks not used for tuning except Classic:

| Track type | Faster by, per track | Mean |
|---|---|---|
| street/73, 83, 93 | 3.5 %, 4.1 %, 1.5 % | **3.0 %** |
| technical/72, 82, 86, 92 | 3.9 %, 2.2 %, 3.0 %, 2.5 % | **2.9 %** |
| Classic (two runs) | 3.2 %, 2.3 % | **2.8 %** |
| flowing/74, 84, 94 | 2.3 %, 2.0 %, 1.4 % | **1.9 %** |
| power/71, 81, 91 | 2.2 %, 1.5 %, 1.8 % | **1.8 %** |
| mixed/75, 85, 95 | 1.7 %, 1.5 %, 2.0 % | **1.7 %** |
| **All 18** | faster in 18 of 18, by 2.5 % or more in 6 | **2.35 %** |

Mean finish 5.0 against 9.7 (loganoe 12.4); a third fewer contacts and track-limit hits. These races were run with two late builds; the last fixes (car choice on a slow computer, full battery in the rain) came during and after them. The final build has run 4-lap full-field races and everything in the next table.

| Alone, new tracks | Before | **Now** | |
|---|---|---|---|
| 50 laps, 12 tracks | 33398 s | **33312 s** | 0.3 % |
| Qualifying, best laps, 12 tracks | 591.9 s | **589.5 s** | 0.4 % |
| Rain, 14 laps, 10 tracks x 4 rain patterns | 36799 s | **36533 s** | 0.7 % |

Alone there is little left: the lap is within 0.5-1.6 % of the best the game's physics allow. Against loganoe's bot over 50 laps (two cars each, starting behind, 6 of these tracks) a late build won 6 of 6; the version before won 5.

**Older results**, measured on Dec 25 2026 with the version before this one and an older version of the game (`fdcea85`), with the tools below under race rules, against `optimal_line_v3.py` and [loganoe/pitwall-bot](https://github.com/loganoe/pitwall-bot) (times summed over tracks; "+" is penalty time still owed at the finish; lower is better):

| Test | `optimal_line_v3` | loganoe | **`time_optimal_v3`** |
|---|---|---|---|
| Solo, 4 laps, 21 tracks | 5611 s | 5213 s + 155 | **5028 s + 0** (faster than loganoe on all 21) |
| Solo, 4 laps, 25 more tracks (seeds 300-304, a few used for tuning) | 6560 s | 6074 s + 220 | **5879 s + 0** (faster than loganoe on all 25) |
| Solo, 50 laps, 6 tracks | 19553 s | 19458 s + 135 | **17472 s + 0** |
| Qualifying, best laps, 21 tracks | no legal lap on 4 tracks | 1126.3 s | **1084.5 s** (faster on 20 of 21) |
| Rain, 14 laps, 6 tracks x 4 rain patterns | 25122 s | 24799 s incl. penalties | **22085 s**, 0 contacts, 2 track limits |

**Races against loganoe's bot**, two teams of each, `time_optimal_v3` starting behind (`tools/grid.py`):

| Race | Won | Contacts per car | Track-limit hits per car |
|---|---|---|---|
| 50 laps, 8 tracks (most used for tuning) | **8 of 8** (mean finish 2.6 and 2.7 against 5.9 and 6.8) | 2.8 against 7.6 | 2.5 against 25.9 |
| 20 laps, 11 tracks never used in tuning (seeds 600-602), two runs | **21 of 22** (mean finish 3.2 against 5.8) | 1.5 against 3.9 | 1.4 against 12.0 |

The version before that one, on the same 20-lap races, won 15 of 22. Its time per car was only 0.2 % slower (margin of error 0.4 %), and on another set of 11 unused tracks an almost final build won 20 of 22 against its 21, so over 20 laps the gain is small. Over 50 laps it is clearer: 0.6 % quicker alone, and flowing/24 is won for the first time.

Known limits: in a full field it is still about 5 % slower than alone, mostly from being off its line around slower cars and from knocks. loganoe's bot is usually ahead of it for the first few laps of a full-field race: it brakes later into the first corners and takes the penalties. Races vary a lot from run to run. Nothing here has been run on the live site. Design notes and lessons: `notes.md` §7.

### `bots/optimal_line_v3.py` — hand-tuned, precomputed racing line

A pure-pursuit style controller built around a precomputed whole-lap racing line:

- On `setup()`, builds a **minimum-curvature racing line** around the entire closed lap: a box-constrained least-squares solve for the lateral offset that minimises summed squared path curvature (linearised, projected Gauss-Seidel, ~0.05 s), kept 1 m inside the white line (the sim gives kerb grip, x0.92, once the car centre passes it). This replaced an earlier curvature-proportional heuristic line that turned out to barely reduce curvature versus the centreline (see `notes.md` §5, item 7). The old heuristic line (Tikhonov-smoothed, because a direct curvature-cancelling solve is ill-posed on a closed loop) stays as the fallback if the solve fails or comes out worse.
- Uses the precomputed line's curvature for a lookahead braking pass, and the precomputed lateral offset for steering, instead of a purely reactive window.
- Exploits API v3 physics: tyre thermal/load-weighted grip, wake/drafting-aware downforce and drag, per-wheel brake bias, and ERS thermal-limit gating.
- **Robustness pass (Dec 2026)**, all measured with `tools/bench.py`: overspeed-aware brake cap (no more coasting into hairpins), Gipps-style car following instead of step-change dodging, slide-aware corner planning, and tyre management (grip-use eases off as tyres overheat; pits on lost grip, not just wear), a **rain margin** (grip-use eases off with local wetness, so the car stops sliding off while the track is still getting wetter), the **minimum-curvature line** above (every corner is taken on a wider radius: slowest corner speeds street/13 67 → 84, technical/12 78 → 91, power/11 110 → 120, Classic 121 → 129 km/h), and a **pre-emptive traction control** (throttle fades from 3° of slip angle, instead of waiting for the sim to flag a slide). `GRIP_USE` went 0.98 → 0.88 with the wider line: that is the clean point, and lap time barely moves between 0.98 and 0.90. See `notes.md` §5 for the diagnosis.

Benchmark, original → current (21 tracks: Classic + 4 seeds each of power/technical/street/flowing/mixed; dry):

| Suite | Collisions | Off-track | Time |
|---|---|---|---|
| Solo, 4 laps | 9 → 0 | 206 s → 0 | summed mean lap −11.7 % |
| 5 identical cars, 3 laps | 87 → 0 | 945 s → 0 | −9.2 % |
| 8-car field with `examples/` v1/v2/v3 bots, 3 laps | 285 → 20 | 2201 s → 63 s | −16.1 % |
| Solo 20-lap stints (10 tracks) | 96 → 0 | 1567 s → 0 | −15.2 % |

Rain, original → current (20-lap solo stints on 6 tracks: Classic, power/11, technical/12, flowing/14, street/13, mixed/15; one scripted rain cell, `BENCH_RAIN=start,duration,peak`; the bot picks inters/wets itself):

| Rain cell | Track-limit hits (+5 s each) | Collisions | Summed finish time |
|---|---|---|---|
| 300 s + 420 s, peak 0.9 | 280 → 1 | 93 → 0 | −40 % |
| from the start, 900 s, peak 1.0 | 411 → 1 | 148 → 0 | −36 % (original: 1 DNF) |
| 600 s + 200 s, peak 0.5 | 133 → 0 | 35 → 0 | −23 % |
| 100 s + 240 s, peak 0.6 | 169 → 0 | 46 → 0 | −26 % |

Overtaking was measured rather than assumed (`tools/bench.py pass`: the candidate starts **last** behind five slower or equal-pace copies of our own bot, or behind the `examples/` bots, 4 laps, 21 tracks): it finishes first on all 21 tracks in every variant with zero contact, so slipstream plus the racing line already do the passing against slower cars. What this does *not* show is behaviour against a rival of equal or better pace that defends its line; there is no explicit overtaking logic.

Classic best lap: 63.1 s (original 65.6 s). Known gaps: no explicit overtaking or defending (see above); in the heaviest rain (wet from lap 1) ~11 s off-track and one excursion remain over the 6-track set; real qualifying sessions were not benchmarked (`GRIP_USE_QUALI` was scaled with the race value, 1.00 → 0.90, but is untested). In the 8-car mixed field the remaining contacts are mostly other bots' wrecks.

### `bots/neural_net_v3.py` — behavior-cloned neural net (retrained on the current teacher, Dec 20 2026, H100)

A 95 → 256 → 96 → 3 tanh MLP with a linear input→output skip (49.8 k parameters) imitating `optimal_line_v3.py`'s steer / throttle / brake. The forward pass is pure Python (numpy is used only in `setup()` to build the same minimum-curvature line as the teacher and for two `np.interp` lookups per tick). The weights are embedded as base64 float16 because the game rejects bot scripts over 200 000 characters (the bot is ~170 k). Everything that is not the control decision (setup, tyre choice, pit rule incl. tyre-only-grip, DRS, ERS, brake bias, pit-lane autopilot) is shared with the teacher and not learned.

- **Inputs** (`extract_features` in `tools/nn/bot_template.py`): 16 ego/tyre values (incl. local wetness); 22 signed centreline curvatures ahead (10 m steps to 160 m, then every 50 m to 400 m) **and the same 22 for the racing line**; 8 racing-line lateral offsets 6-100 m ahead (relative to the car); the teacher's pure-pursuit steer on that line (a helper input); 3 physics speed-headroom values (friction-circle corner-speed + braking envelope over the *line's* curvature, with the teacher's `GRIP_USE` 0.88, thermal and wet derates) plus 4 "pedal law on that envelope" helpers; for the nearest 3 cars ahead in the lane corridor `track_gap`, nearness, lateral-offset difference, closing speed, `rel_x`, `rel_y`; and the Gipps safe-speed headroom for cars in my lane. **No lidar** (see below). The post-net steps shared with the teacher are the overspeed-scaled brake cap, the slide recovery (`+0.08*v_lat`) and the pre-emptive traction control; labels are collected without the two throttle/steer terms the bot re-applies (`tc_factor`).
- **Training data**: teacher demonstrations on 150 generated tracks (seeds 100-129 of power/technical/street/flowing/mixed) + Classic - solo, 5-car, mixed fields with the `examples/` bots, 20-lap stints through tyre wear and pit stops, steering-noise-perturbed teacher runs (labels stay clean), **and the same jobs again under a scripted rain cell** (wet from the start up to a mid-race shower; ~40 % of the states) - 4.3 M states; then two DAgger rounds (the student drives, the teacher relabels every state it visits; 4.0 M + 4.2 M states). Validation is **by track**: seeds 200-211 never appear in any dataset and were used to pick epochs, loss and the training seed. The 21 benchmark tracks (seeds 11-45) and a second never-used set of 30 tracks (seeds 300-305) were run once, for the numbers below.
- **Recipe that shipped**: all three datasets, 64 epochs, 256-96, *symmetric* loss (`--under-brake 1 --over-throttle 1 --trouble-w 2`), best of 4 training seeds on the validation tracks (the seeds alone spread solo time by 1.3 % and off-track time from 3 to 33 s). Data collection ~25-35 min per round on the box's 25 cores, training ~5 min on the H100 (the whole dataset sits on the GPU).
- **Result** vs the current teacher, on the 21 benchmark tracks (dry, finish time summed over scored cars; both measured with `tools/nn/evalbot.py --tracks bench` on the same game checkout):

| Suite | teacher `optimal_line_v3` | **this NN** |
|---|---|---|
| Solo, 4 laps | 5555 s, 0 coll, 0 s off | 5568 s (+0.2 %), **0 coll, 0 s off** |
| 5 identical cars, 3 laps | 21404 s, 0 / 0 s | 21450 s (+0.2 %), **0 / 0 s** |
| 8-car field (`examples/` template, apex, v3, v2), 3 laps | 17975 s, 15 coll, 37 s off, 8 exc | 18039 s (+0.4 %), 18 coll, 55 s off, 13 exc, 1 tow |
| Solo 20-lap stints (6 tracks) | 8273 s, 0 / 0 s | 8326 s (+0.6 %), 0 / 0 s |

  Classic best lap 62.98 s (teacher 63.06 s; the previous network was 66.7 s). On the 30 never-used tracks (seeds 300-305): solo +0.2 % (7749 vs 7736 s, 1.4 s off-track), 5-car +0.2 % (0 coll, 0 s), mixed field -0.04 % (20 coll vs the teacher's 34), stints -0.2 %. On the 60 validation tracks: solo +0.07 %, 5-car +0.14 % (6 collisions vs 0), mixed -0.07 %, stints +0.04 %. The previous network was about 5 % slower than this teacher and had no rain margin.
  Rain, 20-lap stints on 6 tracks (Classic, street/13, technical/22, power/11, flowing/14, mixed/25), teacher → NN, collisions 0 → 0 in every cell:

| Rain cell | teacher | NN |
|---|---|---|
| 300 s + 420 s, peak 0.9 | 9691 s, 17.6 s off, 1 exc | 9648 s (-0.4 %), 0 s off |
| from the start, 900 s, peak 1.0 | 10495 s, 11.5 s off, 1 exc | 10502 s (+0.1 %), 13.2 s off, 2 exc |
| 600 s + 200 s, peak 0.5 | 8542 s, 0 s off | 8603 s (+0.7 %), 13.6 s off, 3 exc |
| 100 s + 240 s, peak 0.6 | 8949 s, 0 s off | 9055 s (+1.2 %), 28.7 s off, 9 exc |

- **Known limits**: in light, short rain (peak 0.5-0.6) it still drifts off-track now and then (3 and 9 track-limit hits over 6 tracks x 20 laps, vs 0 for the teacher), i.e. it handles the rain *transitions* a little worse than the hand-coded margin. The 5-car suite on the validation tracks had 6 collisions (teacher 0); across the ~16 variants trained for this retrain that suite ranged from 0 to 8 collisions, so read it as a real but noisy weakness. It inherits the teacher's gaps (no explicit overtaking; real qualifying not validated); `state["cars"]` fields (`track_gap`, `lateral_offset`, `speed`, `rel_x`, `rel_y`, `in_pit`, `ghost`) must be present; the physics helper inputs read `me["wheels"]`, `optimum_temp`, `surface`, `wetness` and `params`, so a game version that changes those needs a retrain. The learned part is a *clone*: it does not out-drive the teacher (it matches it to within ~0.5 % here), so any improvement in pace has to come from the teacher first, then a retrain.
- **Rebuilding / retraining**: see "Neural-net pipeline" below. The 63-input network that imitated the *previous* teacher is not kept; the 12-race network is `bots/neural_net_v3_legacy.py`.

## Non-learned parts

`optimal_line_v3.py` and `neural_net_v3.py` share non-control logic (tyre pick, pit strategy, DRS/ERS/brake-bias heuristics) that isn't learned — only the core steer/throttle/brake decision differs between them.

## Benchmarking

`tools/bench.py` runs bots in-process against the real game simulation (deterministic, ~25 s for a 21-track sweep on a 12-core Mac). It needs a checkout of the game repo and a Python 3.10+ with numpy:

```bash
export PITWALL_GAME=~/src/pitwall          # checkout of siddharthahiremath/pitwall (API v3)
python tools/bench.py solo  bots/optimal_line_v3.py --laps 4
python tools/bench.py race  bots/optimal_line_v3.py --cars 5
python tools/bench.py mixed bots/optimal_line_v3.py examples/template.py examples/apex.py examples/v3_template.py --cars 8
python tools/bench.py solo  bots/optimal_line_v3.py --laps 20 --tracks classic/0,street/13   # tyre stints
python tools/bench.py pass  bots/optimal_line_v3.py examples/template.py examples/comet.py --cars 6 --laps 4   # candidate starts last; reports finishing rank
BENCH_RAIN=300,420,0.9 python tools/bench.py solo bots/optimal_line_v3.py --laps 20 --tracks classic/0,street/13   # one rain cell (start s, duration s, peak)
```

`BENCH_RACE=1` turns on race rules in the dry (penalties, DRS), and `BENCH_TOTAL=50` tells the bot how long the race is whatever `--laps` says. Three more tools use the same setup:

```bash
python tools/grid.py --laps 50 --tracks classic/0,power/21 other_bot.py bots/time_optimal_v3.py   # standing start, two cars per bot, race rules
python tools/quali.py --seconds 420 --tracks all bots/time_optimal_v3.py                         # best legal qualifying lap
python tools/grid.py --laps 50 --tracks street/73 new.py other.py old.py new.py old.py ...         # full field: name each bot once per team (11 teams = 22 cars), then swap the places
python tools/knock.py --knocks 24 --tracks classic/0,flowing/24 bots/time_optimal_v3.py           # time and penalties lost after a touch
```

`time_optimal_v3.py` limits its line search by wall-clock time, so its results vary slightly from run to run, and races in traffic vary a lot: repeat them before believing a difference.

It reports collisions, off-track time, track-limit excursions (each is a +5 s penalty in a real race), tow-truck recoveries and lap/finish times, per track and in total. Changes to a bot should be compared before/after on all three modes plus a long stint — solo laps on Classic alone hide most of the failure modes (see `notes.md` §5).

## Neural-net pipeline (`tools/nn/`)

Everything runs in-process against the real game (like `tools/bench.py`), one fresh process per job. Needs `PITWALL_GAME`, numpy, and torch (training only; it uses CUDA when there is one and keeps the whole dataset on the GPU). Works on Python 3.10+ (`bench.pmap` / `collect.run_plan` use `multiprocessing.Pool(maxtasksperchild=1)`, because `ProcessPoolExecutor(max_tasks_per_child=)` is 3.11+). On a many-core box `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, or every rollout process starts one BLAS thread per core and collection stalls.

```bash
export PITWALL_GAME=~/src/pitwall OMP_NUM_THREADS=1
python tools/nn/run.py teacher --out data/r0 -j 25   # round 0: teacher demos, dry + rain, 150 train tracks + Classic (1135 jobs, ~25 min on 25 cores)
python tools/nn/run.py valdata --out data/val        # teacher data on held-out tracks, for the validation loss only
python tools/nn/train.py --data data/r0 --val data/val --hidden 192 96 --epochs 48 --out w/m0.json      # ~3 min on an H100
python tools/nn/build_bot.py w/m0.json -o w/m0_bot.py                    # template + weights -> a bot file
python tools/nn/run.py dagger --student w/m0_bot.py --beta 0.1 --out data/d1 -j 25   # student drives, teacher relabels (~30 min)
python tools/nn/train.py --data data/r0 data/d1 data/d2 --val data/val --hidden 256 96 --epochs 64 \
       --under-brake 1 --over-throttle 1 --trouble-w 2 --seed 1 --out w/m2.json     # the shipped recipe (3 seeds, pick on val)
python tools/nn/evalbot.py w/m2_bot.py --tracks val --suites solo race mixed stint   # closed-loop, 60 held-out tracks
BENCH_RAIN=60,300,0.9 python tools/nn/evalbot.py w/m2_bot.py --tracks val --suites solo   # the same under rain
python tools/nn/evalbot.py w/m2_bot.py --tracks bench --suites solo race mixed stint     # final numbers only (21 benchmark tracks)
```

`bot_template.py` is the bot minus its weights (edit features/post-processing there, never in `bots/neural_net_v3.py`); `collect.py` logs `extract_features()` from that same file, so training and runtime features cannot drift. `tools/nn/weights/neural_net_v3.json` holds the shipped weights (`build_bot.py` turns it into `bots/neural_net_v3.py`). Never `Read` weight files into an LLM conversation. When the *teacher* changes (line, `GRIP_USE`, traction control, rain margin), the template's copies of those constants and of the line solve must change with it, and the net must be retrained - the previous network silently went 5 % slower than its teacher after the minimum-curvature line. See `notes.md` §6 for what mattered and what did not.
