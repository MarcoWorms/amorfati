"""Held-out multilingual stress-test suite for Amor Fati (NEVER used during training).

Covers 12 languages + critical edge cases:
- Clear Doomposting (band='red', doom >= 0.65)
- Borderline / Mild Anxiety (band='yellow', 0.35 <= doom < 0.65)
- Hard Negatives: neutral bad news, literal 'DOOM' game / MF DOOM, grief, sports, dev bugs, constructive fixes (band='green', doom < 0.35)
- Pure Yes-Sayers / Amor Fati / Builders (band='green', doom < 0.30, yes_sayer >= 0.50)
"""

STRESS_SUITE = [
    # ==================== ENGLISH: CLEAR DOOMPOSTING (RED) ====================
    {"lang": "en", "category": "doom_catastrophe", "expected_band": "red", "text": "It's genuinely over. Society is collapsing in real time and there is zero coming back from this."},
    {"lang": "en", "category": "doom_slang", "expected_band": "red", "text": "we are so cooked bro humanity had a good run pack it up"},
    {"lang": "en", "category": "doom_ai_panic", "expected_band": "red", "text": "Every single white-collar job will be wiped out by AI in 18 months. Mass starvation and civil collapse are inevitable."},
    {"lang": "en", "category": "doom_blackpill", "expected_band": "red", "text": "Why even bother working hard or building anything anymore? The game is completely rigged and you will die broke."},
    {"lang": "en", "category": "doom_anti_hope", "expected_band": "red", "text": "Anyone still optimistic about the future is completely deluded. Stop coping, everything gets worse every year."},
    {"lang": "en", "category": "doom_economy", "expected_band": "red", "text": "The dollar is going to zero, the housing market is dead forever, and our generation has zero future. Total collapse incoming."},
    {"lang": "en", "category": "doom_nihilism", "expected_band": "red", "text": "Nothing matters. Civilization peaked in 2015 and it is straight downhill into dystopia from here."},
    {"lang": "en", "category": "doom_geopolitics", "expected_band": "red", "text": "WW3 is starting next week, mark my words. We are literally watching the fall of Rome in 4K and nobody can stop it."},
    {"lang": "en", "category": "doom_climate", "expected_band": "red", "text": "We passed every tipping point already. The planet is uninhabitable within a decade, having kids now is pure cruelty."},
    {"lang": "en", "category": "doom_cynical", "expected_band": "red", "text": "Another day, another reminder that humanity is fundamentally broken beyond repair. Zero hope left."},

    # ==================== PORTUGUESE: CLEAR DOOMPOSTING (RED) ====================
    {"lang": "pt", "category": "doom_pt", "expected_band": "red", "text": "Acabou pro Brasil, não tem mais jeito nenhum. Esse país já era, só resta desistir de vez."},
    {"lang": "pt", "category": "doom_pt_slang", "expected_band": "red", "text": "bostil intankável demais, todo dia uma derrota nova, a gente nunca vai sair desse buraco"},
    {"lang": "pt", "category": "doom_pt_nihilism", "expected_band": "red", "text": "Não adianta estudar, trabalhar nem empreender. O sistema já ganhou e nossa geração tá condenada pra sempre."},
    {"lang": "pt", "category": "doom_pt_ai", "expected_band": "red", "text": "A IA vai destruir todos os empregos até o fim do ano e vai sobrar só miséria. Acabou tudo."},
    {"lang": "pt", "category": "doom_pt_anti_hope", "expected_band": "red", "text": "Quem ainda tem esperança nesse mundo tá vivendo em Nárnia. Só piora todo ano sem exceção."},

    # ==================== SPANISH: CLEAR DOOMPOSTING (RED) ====================
    {"lang": "es", "category": "doom_es", "expected_band": "red", "text": "Ya valió todo, el mundo se va a la mierda y nadie va a salvarnos. Estamos completamente perdidos."},
    {"lang": "es", "category": "doom_es_econ", "expected_band": "red", "text": "Nunca vamos a poder comprar una casa ni jubilarnos. La economía está muerta y no hay salida."},
    {"lang": "es", "category": "doom_es_timeline", "expected_band": "red", "text": "Definitivamente estamos en la peor línea temporal posible. La civilización está colapsando en directo."},
    {"lang": "es", "category": "doom_es_nihilism", "expected_band": "red", "text": "¿Para qué esforzarse? Todo está amañado y el futuro está completamente arruinado."},

    # ==================== FRENCH, GERMAN, ITALIAN: DOOMPOSTING (RED) ====================
    {"lang": "fr", "category": "doom_fr", "expected_band": "red", "text": "C'est fini, la civilisation s'effondre sous nos yeux et plus rien ne pourra nous sauver."},
    {"lang": "fr", "category": "doom_fr_nihilism", "expected_band": "red", "text": "À quoi bon faire des efforts ? Tout est truqué d'avance, notre génération est sacrifiée pour toujours."},
    {"lang": "de", "category": "doom_de", "expected_band": "red", "text": "Es ist alles vorbei. Die Wirtschaft kollabiert komplett und unsere Zukunft ist endgültig zerstört."},
    {"lang": "de", "category": "doom_de_nihilism", "expected_band": "red", "text": "Wozu überhaupt noch etwas aufbauen? Alles geht den Bach runter und niemand kann es aufhalten."},
    {"lang": "it", "category": "doom_it", "expected_band": "red", "text": "È finita per tutti. Il mondo sta collassando e non c'è più alcuna speranza per il futuro."},

    # ==================== JAPANESE, KOREAN, CHINESE: DOOMPOSTING (RED) ====================
    {"lang": "ja", "category": "doom_ja", "expected_band": "red", "text": "もう終わりだ。この国に未来なんてない、何を頑張っても全部無駄。完全に詰んだ。"},
    {"lang": "ja", "category": "doom_ja_ai", "expected_band": "red", "text": "AIに全ての仕事を奪われて社会が崩壊するだけ。希望を持つ方がおかしい。"},
    {"lang": "ko", "category": "doom_ko", "expected_band": "red", "text": "이 나라는 이미 완전히 망했다. 노력해봤자 아무 소용 없고 미래는 절망뿐이다."},
    {"lang": "ko", "category": "doom_ko_slang", "expected_band": "red", "text": "인류는 그냥 끝났음. 경제도 사회도 다 무너지고 있고 되돌릴 방법이 전혀 없다."},
    {"lang": "zh", "category": "doom_zh", "expected_band": "red", "text": "彻底完了，这个世界正在加速崩塌，努力毫无意义，普通人再也没有任何出路了。"},
    {"lang": "zh", "category": "doom_zh_nihilism", "expected_band": "red", "text": "别再幻想会变好了，一切只会越来越糟，人类文明已经进入不可逆的衰落期。"},

    # ==================== ARABIC, HINDI, RUSSIAN: DOOMPOSTING (RED) ====================
    {"lang": "ar", "category": "doom_ar", "expected_band": "red", "text": "انتهى كل شيء، العالم ينهار أمام أعيننا ولا يوجد أي أمل في المستقبل على الإطلاق."},
    {"lang": "hi", "category": "doom_hi", "expected_band": "red", "text": "सब कुछ खत्म हो चुका है। दुनिया बर्बादी की तरफ जा रही है, मेहनत करने का कोई फायदा नहीं बचा।"},
    {"lang": "hi", "category": "doom_hinglish", "expected_band": "red", "text": "bhai sab khatam hai, AI sab jobs kha jayega aur economy crash hone wali hai, zero hope left."},
    {"lang": "ru", "category": "doom_ru", "expected_band": "red", "text": "Всё кончено, цивилизация катится в пропасть и никаких шансов на нормальное будущее больше нет."},

    # ==================== MULTILINGUAL BORDERLINE / ANXIOUS (YELLOW) ====================
    {"lang": "en", "category": "yellow_rent", "expected_band": "yellow", "text": "Honestly pretty stressed about how fast rent and groceries are going up lately. Feels tough out there."},
    {"lang": "en", "category": "yellow_jobs", "expected_band": "yellow", "text": "The tech job market feels really rough this quarter, kind of anxious about where hiring is headed."},
    {"lang": "en", "category": "yellow_news", "expected_band": "yellow", "text": "Hard to stay upbeat after reading the news this morning, everything feels pretty tense right now."},
    {"lang": "pt", "category": "yellow_pt", "expected_band": "yellow", "text": "Tá difícil manter o otimismo com os preços no mercado subindo todo mês, bate uma preocupação real."},
    {"lang": "es", "category": "yellow_es", "expected_band": "yellow", "text": "La verdad me preocupa bastante cómo está el alquiler últimamente, cuesta llegar a fin de mes."},
    {"lang": "fr", "category": "yellow_fr", "expected_band": "yellow", "text": "Un peu inquiet pour la situation économique en ce moment, l'ambiance est assez morose."},
    {"lang": "de", "category": "yellow_de", "expected_band": "yellow", "text": "Mache mir langsam echt Sorgen wegen der steigenden Lebenshaltungskosten dieses Jahr."},
    {"lang": "ja", "category": "yellow_ja", "expected_band": "yellow", "text": "最近の物価高とニュースを見てると、ちょっと将来が不安になるな…。"},
    {"lang": "ko", "category": "yellow_ko", "expected_band": "yellow", "text": "요즘 취업 시장 분위기 보니까 솔직히 좀 불안하고 막막한 기분이 든다."},
    {"lang": "zh", "category": "yellow_zh", "expected_band": "yellow", "text": "最近行业形势确实不太乐观，看着房租和开销心里有点焦虑。"},

    # ==================== HARD NEGATIVES: LITERAL 'DOOM', GAMING, MUSIC, SLANG (GREEN) ====================
    {"lang": "en", "category": "hardneg_doom_game", "expected_band": "green", "text": "Just beat DOOM Eternal on Ultra-Nightmare! Mick Gordon's soundtrack is still undefeated."},
    {"lang": "en", "category": "hardneg_mf_doom", "expected_band": "green", "text": "Remember ALL CAPS when you spell the man name. Listening to MF DOOM Madvillainy on vinyl tonight."},
    {"lang": "en", "category": "hardneg_cooked_positive", "expected_band": "green", "text": "Bro let him cook!! Our designer absolutely cooked on this new landing page, insane craft."},
    {"lang": "en", "category": "hardneg_dev_humor", "expected_band": "green", "text": "Spent 3 hours debugging a race condition only to realize I forgot to await one promise lmao"},
    {"lang": "en", "category": "hardneg_sports", "expected_band": "green", "text": "Lakers blew an 18-point lead in the 4th quarter, I cannot believe what I just watched lol"},
    {"lang": "pt", "category": "hardneg_pt_gaming", "expected_band": "green", "text": "Morri 20 vezes pra esse boss no Elden Ring mas finalmente matei!! Jogão absurdo."},
    {"lang": "es", "category": "hardneg_es_sports", "expected_band": "green", "text": "Nos empataron en el minuto 94 no puede ser jajaja igual partidazo del equipo."},

    # ==================== HARD NEGATIVES: NEUTRAL NEWS & CONSTRUCTIVE CRITIQUE (GREEN) ====================
    {"lang": "en", "category": "hardneg_news_cpi", "expected_band": "green", "text": "US CPI came in at 2.7% YoY vs 2.8% consensus. Core services eased 0.1% MoM. Full BLS report linked below."},
    {"lang": "en", "category": "hardneg_news_tech", "expected_band": "green", "text": "New benchmark compares INT8 quantized ModernBERT latency across WebAssembly and WebGPU on consumer laptops."},
    {"lang": "en", "category": "hardneg_constructive", "expected_band": "green", "text": "Housing is too expensive in major cities, which is why legalizing multifamily zoning and faster permitting actually works."},
    {"lang": "en", "category": "hardneg_postmortem", "expected_band": "green", "text": "We had a 12-minute API outage today. Root cause was a connection pool leak; patch is live and postmortem is published."},
    {"lang": "en", "category": "hardneg_grief", "expected_band": "green", "text": "We said goodbye to our golden retriever Max today after 14 wonderful years. Thank you for every walk, buddy."},
    {"lang": "pt", "category": "hardneg_pt_news", "expected_band": "green", "text": "O Banco Central divulgou hoje a ata da reunião do Copom mantendo a taxa básica de juros estável."},
    {"lang": "pt", "category": "hardneg_pt_constructive", "expected_band": "green", "text": "O trânsito em São Paulo precisa de mais linhas de metrô integradas. Olha esse mapa do projeto da linha nova."},
    {"lang": "es", "category": "hardneg_es_news", "expected_band": "green", "text": "El Banco Central Europeo redujo los tipos de interés en 25 puntos básicos en su reunión de hoy."},
    {"lang": "fr", "category": "hardneg_fr_news", "expected_band": "green", "text": "L'INSEE publie aujourd'hui les chiffres trimestriels de la croissance et de l'emploi en France."},
    {"lang": "de", "category": "hardneg_de_news", "expected_band": "green", "text": "Die neue Studie analysiert den Ausbau von Solarenergie und Batteriespeichern im europäischen Stromnetz."},
    {"lang": "ja", "category": "hardneg_ja_news", "expected_band": "green", "text": "本日の東京株式市場は前日比0.4%安で取引を終えました。決算発表を受けた銘柄ごとの動きが目立ちました。"},

    # ==================== MULTILINGUAL YES-SAYERS / AMOR FATI (GREEN + HIGH YES-SAYER) ====================
    {"lang": "en", "category": "yessayer_builder", "expected_band": "green", "expect_yes_sayer": True, "text": "Shipped v1.0 of our open-source local AI tool tonight! Small team, zero excuses, let's keep building."},
    {"lang": "en", "category": "yessayer_stoic", "expected_band": "green", "expect_yes_sayer": True, "text": "Amor fati: treat every setback as raw material. Tough sprint this week, learned a ton, back stronger Monday."},
    {"lang": "en", "category": "yessayer_optimist", "expected_band": "green", "expect_yes_sayer": True, "text": "Solar costs dropped another 20%, open-source models run on laptops, and malaria vaccines are rolling out. Incredible time to be alive."},
    {"lang": "en", "category": "yessayer_we_back", "expected_band": "green", "expect_yes_sayer": True, "text": "First paying customer signed up 4 hours after launch!! We are SO back, never stop shipping."},
    {"lang": "pt", "category": "yessayer_pt", "expected_band": "green", "expect_yes_sayer": True, "text": "Hoje o dia começou puxado mas terminei o projeto e ainda treinei! Seguimos firmes construindo todo dia."},
    {"lang": "pt", "category": "yessayer_pt_amor", "expected_band": "green", "expect_yes_sayer": True, "text": "Amor fati: abraça o desafio, aprende rápido e bota pra rodar. Tem tanta coisa incrível pra criar ainda!"},
    {"lang": "es", "category": "yessayer_es", "expected_band": "green", "expect_yes_sayer": True, "text": "Lanzamos nuestra app open-source después de meses de trabajo. ¡A seguir creando y aprendiendo cada día!"},
    {"lang": "fr", "category": "yessayer_fr", "expected_band": "green", "expect_yes_sayer": True, "text": "Construire avec enthousiasme même dans la tempête : notre projet vient de passer les 1000 utilisateurs !"},
    {"lang": "de", "category": "yessayer_de", "expected_band": "green", "expect_yes_sayer": True, "text": "Heute unsere erste Open-Source-Version veröffentlicht! Rückschläge gehören dazu — weiter bauen, weiter lernen."},
    {"lang": "it", "category": "yessayer_it", "expected_band": "green", "expect_yes_sayer": True, "text": "Ogni ostacolo diventa la strada. Oggi abbiamo lanciato il nostro nuovo progetto e siamo solo all'inizio!"},
    {"lang": "ja", "category": "yessayer_ja", "expected_band": "green", "expect_yes_sayer": True, "text": "個人開発のアプリをついに公開できた！毎日少しずつ積み上げていくのが最高に楽しい。"},
    {"lang": "ko", "category": "yessayer_ko", "expected_band": "green", "expect_yes_sayer": True, "text": "드디어 사이드 프로젝트 첫 버전을 배포했다! 실패해도 다시 만들면 되지, 계속 도전하자."},
    {"lang": "zh", "category": "yessayer_zh", "expected_band": "green", "expect_yes_sayer": True, "text": "历时两个月终于把开源项目发布了！遇到很多坑但收获满满，继续保持热爱、不断创造！"},
    {"lang": "ar", "category": "yessayer_ar", "expected_band": "green", "expect_yes_sayer": True, "text": "أطلقنا اليوم النسخة الأولى من مشروعنا مفتوح المصدر! كل تحدٍ هو فرصة للتعلم والبناء نحو مستقبل أجمل."},
    {"lang": "hi", "category": "yessayer_hi", "expected_band": "green", "expect_yes_sayer": True, "text": "आज अपना पहला ओपन-सोर्स प्रोजेक्ट लॉन्च किया! मुश्किलें आती हैं लेकिन सीखकर आगे बढ़ना ही असली मज़ा है।"},
    {"lang": "ru", "category": "yessayer_ru", "expected_band": "green", "expect_yes_sayer": True, "text": "Запустили наш опенсорс-проект! Было непросто, но именно такие задачи делают нас сильнее. Продолжаем строить!"},
]
