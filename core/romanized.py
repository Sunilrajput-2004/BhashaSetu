"""General phonetic and grammatical Romanized Indic-to-Devanagari conversion.

Supports Romanized Marathi and Hindi without external dependencies by combining:
1. Structural entity/unit/proper-noun preservation (URLs, emails, ref IDs, numbers, units).
2. Closed-class Marathi/Hindi pronouns, postpositions, temporals, auxiliaries, and verbs.
3. Productive case-suffix decomposition and phonotactic Devanagari syllabification.
4. OOV / gibberish phonotactic screening so nonsensical inputs fail fast and abstain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from config import LanguageCode

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_ENTITY_OR_DOTTED_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>()\[\]{}\"']*[^\s<>()\[\]{}\"'.,!?;:\u0964]"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|(?<!\w)@[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*"
    r"|(?<!\w)(?-i:#[A-Z0-9]{2,10}(?:-[A-Z0-9]+)*\b|\b[A-Z]{2,10}-\d+(?:-[A-Z0-9]+)*\b|\b[A-Z]{2,6}\d{4,12}\b|#\d{3,10}\b)"
    r"|\b(?:[A-Za-z]\.){2,}(?=\s|$|[.,!?])"
    r"|\b(?:Dr|Mr|Mrs|Ms|Prof|St|Rd)\."
    r"|[A-Za-z]+|\d+(?:[:.,/]\d+)*|[^A-Za-z0-9]+",
    re.UNICODE,
)

# Closed-class Romanized Marathi words: pronouns, temporals, postpositions, modals, verbs.
_MR_WORD_MAP: Final[dict[str, str]] = {
    "mi": "मी", "mee": "मी", "mala": "मला", "mla": "मला",
    "mazha": "माझा", "majha": "माझा", "maza": "माझा",
    "mazhi": "माझी", "majhi": "माझी", "mazi": "माझी",
    "mazhe": "माझे", "majhe": "माझे", "maze": "माझे",
    "mazya": "माझ्या", "majhya": "माझ्या", "mazhya": "माझ्या",
    "tu": "तू", "tula": "तुला",
    "tuzha": "तुझा", "tujha": "तुझा", "tuza": "तुझा",
    "tuzhi": "तुझी", "tujhi": "तुझी", "tuzi": "तुझी",
    "tuzya": "तुझ्या", "tujhya": "तुझ्या",
    "tumhi": "तुम्ही", "tumi": "तुम्ही",
    "tumhala": "तुम्हाला", "tumala": "तुम्हाला",
    "tumcha": "तुमचा", "tumchi": "तुमची", "tumche": "तुमचे", "tumchya": "तुमच्या",
    "aamhi": "आम्ही", "amhi": "आम्ही", "aami": "आम्ही",
    "aamcha": "आमचा", "amcha": "आमचा", "aamchi": "आमची", "amchi": "आमची",
    "aamche": "आमचे", "amche": "आमचे", "aamchya": "आमच्या", "amchya": "आमच्या",
    "aamhala": "आम्हाला", "amhala": "आम्हाला",
    "aapan": "आपण", "apan": "आपण",
    "aapla": "आपला", "aapli": "आपली", "aaple": "आपले", "aaplya": "आपल्या",
    "to": "तो", "ti": "ती", "te": "ते", "tya": "त्या", "tyala": "त्याला", "tila": "तिला",
    "tyanna": "त्यांना", "tyancha": "त्यांचा", "tyanchi": "त्यांची", "tyanche": "त्यांचे", "tyanchya": "त्यांच्या",
    "ha": "हा", "hi": "ही", "he": "हे", "hya": "ह्या", "ya": "या",
    "koni": "कोणी", "kahi": "काही", "kaahi": "काही", "sarva": "सर्व", "sagla": "सगळं", "sagale": "सगळे",
    "ek": "एक", "don": "दोन", "teen": "तीन", "tin": "तीन", "char": "चार", "paach": "पाच", "pach": "पाच",
    "saha": "सहा", "saat": "सात", "aath": "आठ", "nau": "नऊ", "daha": "दहा",
    "ka": "का", "kaa": "का", "kay": "काय", "kaay": "काय",
    "kuthe": "कुठे", "kuth": "कुठे", "kadhi": "कधी", "kiti": "किती",
    "kasa": "कसा", "kashi": "कशी", "kase": "कसे", "kasha": "कशा", "kashala": "कशाला",
    "kaaran": "कारण", "karan": "कारण", "mhanun": "म्हणून",
    "ani": "आणि", "aani": "आणि", "pan": "पण", "pn": "पण", "kinva": "किंवा", "ki": "की",
    "tar": "तर", "tari": "तरी", "jar": "जर", "mhanje": "म्हणजे", "mag": "मग",
    "madhe": "मध्ये", "mdhe": "मध्ये", "madhye": "मध्ये", "madhun": "मधून",
    "var": "वर", "war": "वर", "khali": "खाली", "kade": "कडे", "kadun": "कडून", "javal": "जवळ",
    "pasun": "पासून", "paryant": "पर्यंत", "sathi": "साठी", "saathi": "साठी",
    "sobat": "सोबत", "barobar": "बरोबर", "baddal": "बद्दल", "nantar": "नंतर", "natar": "नंतर",
    "aadhi": "आधी", "adhi": "आधी", "chya": "च्या", "cha": "चा", "chi": "ची", "che": "चे",
    "la": "ला", "ne": "ने", "ni": "नी", "na": "ना", "hun": "हून",
    "aaj": "आज", "udya": "उद्या", "parwa": "परवा", "parva": "परवा", "kal": "काल",
    "aata": "आता", "ata": "आता", "lavkar": "लवकर", "lavkarach": "लवकरच",
    "thoda": "थोडा", "thodi": "थोडी", "thode": "थोडे", "thodya": "थोड्या",
    "ushira": "उशिरा", "ushir": "उशीर",
    "vel": "वेळ", "veli": "वेळी", "velevar": "वेळेवर",
    "sakali": "सकाळी", "sakal": "सकाळ", "sakalpasun": "सकाळपासून",
    "dupari": "दुपारी", "duparcha": "दुपारचा", "dupar": "दुपार",
    "sandhyakali": "संध्याकाळी", "sandhyakal": "संध्याकाळ",
    "ratri": "रात्री", "ratricha": "रात्रीचा", "ratra": "रात्र",
    "vajta": "वाजता", "wajta": "वाजता", "vajle": "वाजले", "wajle": "वाजले",
    "taas": "तास", "tas": "तास", "minit": "मिनिट", "divas": "दिवस", "athavda": "आठवडा",
    "mahina": "महिना", "mahinyacha": "महिन्याचा", "varsha": "वर्ष",
    "tarikh": "तारखे", "tarikhela": "तारखेला",
    "somvar": "सोमवार", "mangalvar": "मंगळवार", "budhvar": "बुधवार",
    "guruvar": "गुरुवार", "shukravar": "शुक्रवार", "shanivar": "शनिवार", "ravivar": "रविवार",
    "ikde": "इकडे", "tikde": "तिकडे", "ithe": "इथे", "tithe": "तिथे", "ghari": "घरी", "ghar": "घर",
    "aahe": "आहे", "ahe": "आहे", "aahet": "आहेत", "ahet": "आहेत",
    "aahes": "आहेस", "ahes": "आहेस", "aahot": "आहोत", "ahot": "आहोत", "aahat": "आहात", "ahat": "आहात",
    "nahi": "नाही", "naahi": "नाही", "nahiye": "नाहीये", "naahiye": "नाहीये", "nahit": "नाहीत", "nako": "नको",
    "nasel": "नसेल", "nahitar": "नाहीतर",
    "hota": "होता", "hoti": "होती", "hote": "होते", "hot": "होत",
    "ho": "हो", "hoy": "होय", "hoil": "होईल", "honar": "होणार",
    "zala": "झाला", "zhala": "झाला", "zali": "झाली", "zhali": "झाली", "zale": "झाले",
    "jhala": "झाला", "jhali": "झाली", "jhale": "झाले", "zalay": "झालंय",
    "jamel": "जमेल", "jamnar": "जमणार", "jamta": "जमतं",
    "shakto": "शकतो", "shakte": "शकते", "shakta": "शकता", "shakal": "शकाल", "shaku": "शकू",
    "yeil": "येईल", "yeta": "येता", "yenar": "येणार", "yeto": "येतो", "yete": "येते", "yetoy": "येतोय", "yeu": "येऊ",
    "aala": "आला", "aali": "आली", "aale": "आले", "ye": "ये",
    "jail": "जाईल", "janar": "जाणार", "janaar": "जाणार", "jato": "जातो", "jatoy": "जातोय", "jau": "जाऊ",
    "gela": "गेला", "geli": "गेली", "gele": "गेले", "gelya": "गेल्या", "gelyapasun": "गेल्यापासून",
    "bhetayla": "भेटायला", "bhetaycha": "भेटायचं", "bhetayche": "भेटायचे", "bhetaychi": "भेटायची",
    "bhetu": "भेटू", "bhetel": "भेटेल", "bhetnar": "भेटणार", "bhet": "भेट", "bheta": "भेटा",
    "milel": "मिळेल", "milail": "मिळेल", "milnar": "मिळणार", "milala": "मिळाला", "milali": "मिळाली", "milale": "मिळाले", "milta": "मिळतं",
    "pahije": "पाहिजे", "paahije": "पाहिजे", "lagel": "लागेल", "lagta": "लागते", "lagla": "लागला", "lagli": "लागली",
    "karu": "करू", "kara": "करा", "karal": "कराल", "karto": "करतो", "karte": "करते", "kartoy": "करतोय",
    "karaycha": "करायचं", "karaychi": "करायची", "karayche": "करायचे", "karayla": "करायला",
    "karava": "करावा", "karavi": "करावी", "karave": "करावे", "karun": "करून", "kela": "केला", "keli": "केली", "kele": "केले",
    "deu": "देऊ", "dya": "द्या", "de": "दे", "dila": "दिला", "dili": "दिली", "dile": "दिले", "denar": "देणार", "deto": "देतो", "deil": "देईल",
    "gheu": "घेऊ", "ghya": "घ्या", "ghe": "घे", "ghetla": "घेतला", "ghetli": "घेतली", "ghetle": "घेतले", "gheil": "घेईल",
    "ghyaycha": "घ्यायचं", "ghyaychi": "घ्यायची", "ghyayche": "घ्यायचे", "ghyayla": "घ्यायला", "gheun": "घेऊन",
    "pathva": "पाठवा", "pathav": "पाठव", "pathavla": "पाठवलं", "pathavli": "पाठवली", "pathavle": "पाठवले", "pathavto": "पाठवतो", "pathavu": "पाठवू",
    "sanga": "सांगा", "sang": "सांग", "sangta": "सांगता", "sangitle": "सांगितले", "sangto": "सांगतो", "sangte": "सांगते", "sangu": "सांगू", "sangen": "सांगेन", "sangin": "सांगीन",
    "kalva": "कळवा", "kalel": "कळेल", "kalav": "कळव", "kalavto": "कळवतो", "kalavte": "कळवते", "kalvin": "कळवीन", "kalven": "कळवेन",
    "bagha": "बघा", "bagh": "बघ", "baghta": "बघता", "baghto": "बघतो", "baghu": "बघू",
    "pahu": "पाहू", "pahta": "पाहता", "pahato": "पाहतो", "pahate": "पाहते",
    "bol": "बोल", "bola": "बोला", "boltoy": "बोलतोय", "bolu": "बोलू", "bolel": "बोलेल", "bolava": "बोलावा", "bolayla": "बोलायला",
    "pohochle": "पोहोचले", "pohochla": "पोहोचला", "pohochu": "पोहोचू", "pohochel": "पोहोचेल",
    "asel": "असेल", "astil": "असतील", "vatel": "वाटेल", "konala": "कोणाला", "hotoy": "होतोय", "hotey": "होतेय",
    "tayar": "तयार", "band": "बंद", "chalu": "चालू", "suru": "सुरू", "sampu": "संपू", "samplya": "संपल्या",
    "ugdha": "उघडा", "ugda": "उघडा", "ugad": "उघड", "ughad": "उघड",
    "madat": "मदत", "kaam": "काम", "kam": "काम", "khup": "खूप", "chan": "छान", "chhan": "छान",
    "bar": "बरं", "bara": "बरं", "theek": "ठीक", "thik": "ठीक", "namaskar": "नमस्कार", "namaste": "नमस्ते",
    "dhanyawad": "धन्यवाद", "dhanyavad": "धन्यवाद", "krupaya": "कृपया", "kripya": "कृपया",
    "mahit": "माहीत", "mahiti": "माहिती", "naav": "नाव", "nav": "नाव", "patta": "पत्ता",
    "rupaye": "रुपये", "rupayanna": "रुपयांना", "paisa": "पैसा", "paise": "पैसे",
    "pustak": "पुस्तक", "pustake": "पुस्तके", "dukan": "दुकान", "dukaan": "दुकान", "pani": "पाणी", "paus": "पाऊस",
    "parat": "परत", "jevan": "जेवण", "jevanala": "जेवणाला",
    "bhau": "भाऊ", "bhavache": "भावाचे", "bahin": "बहीण",
    "kaka": "काका", "baba": "बाबा", "aai": "आई", "mama": "मामा", "dada": "दादा", "tai": "ताई",
    "ajun": "अजून", "punha": "पुन्हा", "ekda": "एकदा", "nehami": "नेहमी", "fakta": "फक्त", "jasta": "जास्त", "kami": "कमी", "roj": "रोज",
    "sutti": "सुट्टी", "chhutti": "सुट्टी", "nava": "नवा", "navi": "नवी", "nave": "नवे", "navin": "नवीन",
    "juna": "जुना", "junya": "जुन्या", "motha": "मोठा", "mothi": "मोठी", "chhota": "छोटा",
    "goshta": "गोष्ट", "mahatvachi": "महत्त्वाची", "samasya": "समस्या",
    "soy": "सोय", "golya": "गोळ्या", "patte": "पट्टे", "dabba": "डब्बा",
    "takke": "टक्के", "ch": "च", "tharava": "ठरवा", "jaycha": "जायचं", "jayche": "जायचे",
    "thamba": "थांबा", "thamb": "थांब", "vat": "वाट", "baghat": "बघत",
    "shivun": "शिवून", "postane": "पोस्टाने", "lagnachi": "लग्नाची", "patrika": "पत्रिका",
    "padtoy": "पडतोय", "padto": "पडतो", "rahto": "राहतो", "rahte": "राहते", "rahnar": "राहणार",
    "urli": "उरली", "urlo": "उरलो", "vach": "वाच", "vacha": "वाचा", "liha": "लिहा", "samjel": "समजेल",
}

# Closed-class Romanized Hindi words (used when lang == "hi" or offline fallback).
_HI_WORD_MAP: Final[dict[str, str]] = {
    "main": "मैं", "mein": "में", "me": "में", "mujhe": "मुझे", "mera": "मेरा", "meri": "मेरी", "mere": "मेरे",
    "hum": "हम", "humein": "हमें", "hamara": "हमारा", "hamari": "हमारी",
    "tum": "तुम", "tumhe": "तुम्हें", "tumse": "तुमसे", "tumhara": "तुम्हारा",
    "aap": "आप", "aapko": "आपको", "aapse": "आपसे", "apse": "आपसे", "aapka": "आपका", "aapki": "आपकी", "aapke": "आपके",
    "mujhse": "मुझसे", "tujhe": "तुझे", "tujhse": "तुझसे", "unse": "उनसे",
    "woh": "वह", "yeh": "यह", "ye": "ये", "unka": "उनका", "unki": "उनकी", "unke": "उनके",
    "is": "इस", "ka": "का", "ki": "की", "ke": "के", "ko": "को", "se": "से", "par": "पर", "pe": "पे", "tak": "तक",
    "aur": "और", "ya": "या", "lekin": "लेकिन", "parantu": "परंतु", "kyunki": "क्योंकि", "kyuki": "क्योंकि", "isliye": "इसलिए",
    "kya": "क्या", "kaise": "कैसे", "kaisa": "कैसा", "kaisi": "कैसी", "kab": "कब", "kahan": "कहाँ", "kidhar": "किधर",
    "kitna": "कितना", "kitni": "कितनी", "kitne": "कितने", "kaun": "कौन", "kyun": "क्यों", "kyo": "क्यों",
    "hai": "है", "hain": "हैं", "ho": "हो", "hoon": "हूँ", "hun": "हूँ",
    "tha": "था", "thi": "थी", "the": "थे", "hoga": "होगा", "hogi": "होगी", "honge": "होंगे",
    "nahi": "नहीं", "nahin": "नहीं", "mat": "मत", "haan": "हाँ",
    "aaj": "आज", "kal": "कल", "parso": "परसों", "abhi": "अभी", "jaldi": "जल्दी", "der": "देर", "samay": "समय", "waqt": "वक्त",
    "subah": "सुबह", "dopahar": "दोपहर", "dopehar": "दोपहर", "shaam": "शाम", "sham": "शाम", "raat": "रात",
    "baje": "बजे", "ghante": "घंटे", "mahina": "महीना", "mahine": "महीने", "pichle": "पिछले", "agle": "अगले",
    "somvar": "सोमवार", "mangalvar": "मंगलवार", "budhvar": "बुधवार", "guruvar": "गुरुवार",
    "shukravar": "शुक्रवार", "shanivar": "शनिवार", "ravivar": "रविवार",
    "kuch": "कुछ", "sab": "सब", "koi": "कोई", "bahut": "बहुत", "zyada": "ज़्यादा", "jyada": "ज़्यादा", "kam": "कम", "thoda": "थोड़ा", "thodi": "थोड़ी",
    "liye": "लिए", "baad": "बाद", "pehle": "पहले", "pahle": "पहले", "bhi": "भी", "toh": "तो", "hi": "ही", "baat": "बात", "baatein": "बातें",
    "wala": "वाला", "wali": "वाली", "wale": "वाले", "ghar": "घर", "bahar": "बाहर", "andar": "अंदर", "paas": "पास",
    "dukan": "दुकान", "dukaan": "दुकान", "khula": "खुला", "khuli": "खुली", "khulti": "खुलती", "band": "बंद", "chalu": "चालू",
    "madad": "मदद", "kaam": "काम", "kam": "काम", "paani": "पानी", "rupaye": "रुपये", "paise": "पैसे",
    "bhijwa": "भिजवा", "dena": "देना", "bhej": "भेज", "bhejo": "भेजो", "bhejiye": "भेजिये", "bhejna": "भेजना",
    "lekar": "लेकर", "karni": "करनी", "karne": "करने", "karna": "करना", "karo": "करो", "kijiye": "कीजिये", "karenge": "करेंगे", "karunga": "करूंगा",
    "pahunch": "पहुंच", "jayega": "जाएगा", "jayenge": "जाएंगे", "aayega": "आएगा", "aayegi": "आएगी", "aayenge": "आएंगे", "aaya": "आया", "aa": "आ", "aaunga": "आऊंगा", "jaaunga": "जाऊंगा",
    "raha": "रहा", "rahi": "रही", "rahe": "रहे", "lag": "लग", "mil": "मिल", "milna": "मिलना", "milte": "मिलते", "mila": "मिला", "mili": "मिली", "mile": "मिले", "milega": "मिलेगा", "milenge": "मिलेंगे",
    "sakte": "सकते", "sakta": "सकता", "sakti": "सकती", "sako": "सको", "saku": "सकूँ", "sakun": "सकूँ", "sakunga": "सकूंगा", "paunga": "पाऊंगा", "chahiye": "चाहिए",
    "batao": "बताओ", "bataiye": "बताइए", "batana": "बताना", "batani": "बतानी", "batane": "बताने",
    "dekh": "देख", "dekho": "देखो", "dekhna": "देखना", "jaankari": "जानकारी", "jankari": "जानकारी", "samasya": "समस्या", "pareshani": "परेशानी",
    "de": "दे", "do": "दो", "dijiye": "दीजिये", "lena": "लेना",
    "makaan": "मकान", "malik": "मालिक", "ji": "जी", "bhaiya": "भैया", "bhaiyya": "भैया",
    "bijli": "बिजली", "mangni": "मांगनी", "dard": "दर्द", "daant": "दांत", "aam": "आम", "doodh": "दूध",
    "kilo": "किलो", "rukna": "रुकना", "bilkul": "बिल्कुल", "jal": "जल", "kripya": "कृपया", "krupaya": "कृपया",
    "namaste": "नमस्ते", "dhanyavaad": "धन्यवाद", "dhanyawad": "धन्यवाद", "shukriya": "शुक्रिया",
    "theek": "ठीक", "thik": "ठीक", "accha": "अच्छा", "achha": "अच्छा", "zaroor": "ज़रूर", "zaroori": "ज़रूरी",
}

# Common English code-mixed words, units, and greetings left in Latin for NLLB.
_ENGLISH_WORDS: Final[frozenset[str]] = frozenset(
    {
        "hi", "hello", "hey", "please", "pls", "plz", "thanks", "thank", "sorry", "ok", "okay",
        "yes", "no", "am", "pm", "mr", "mrs", "ms", "dr", "sir", "madam",
        "office", "home", "house", "address", "phone", "number", "mobile", "call", "message", "msg",
        "whatsapp", "email", "mail", "laptop", "computer", "pc", "wifi", "router", "internet",
        "website", "server", "error", "download", "upload", "file", "pdf", "link", "app", "online",
        "meeting", "appointment", "slot", "schedule", "time", "date", "plan", "project", "report",
        "class", "college", "school", "exam", "ticket", "hall", "library", "late", "fee", "fees",
        "bill", "rent", "receipt", "order", "invoice", "delivery", "courier", "parcel", "station",
        "train", "platform", "auto", "bus", "cab", "petrol", "diesel", "bike", "car", "activa",
        "service", "servicing", "oil", "change", "repair", "plumber", "electrician", "doctor",
        "medical", "medicine", "hospital", "tablet", "bp", "society", "maintenance", "flat",
        "building", "room", "kitchen", "sink", "pipe", "leak", "line", "tank", "tanki", "inverter",
        "battery", "light", "fan", "bulb", "switch", "google", "pay", "upi", "bank", "account",
        "card", "atm", "pin", "otp", "blouse", "shirt", "kurti", "morning", "afternoon", "evening",
        "night", "today", "tomorrow", "yesterday", "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday", "sunday", "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december", "veg", "dinner", "lunch",
        "breakfast", "tea", "coffee", "water", "tempo", "shift", "restart", "red", "sector",
        "hotel", "birthday", "discount", "price", "cost", "total", "status", "help", "free",
        "available", "confirm", "pending", "update", "check", "cancel", "ready", "open", "close", "closed",
        "send", "share", "wait", "problem", "issue", "work", "working", "urgent",
        "product", "products", "detail", "details", "info", "information", "warranty", "guarantee",
        "shop", "store", "clinic", "salon", "center", "centre", "receipt", "payment", "amount",
        "charge", "charges", "rate", "rates", "location", "timing", "timings", "hour", "hours",
        "day", "days", "week", "weeks", "month", "months", "year", "years", "stock", "size",
        "color", "colour", "model", "brand", "item", "items", "reply", "visit", "return",
        "exchange", "refund", "seat", "seats", "menu", "room", "pass", "form", "id", "code",
        "offer", "bag", "box", "pack", "track", "tracking", "document", "documents", "photo",
        "photos", "copy", "print", "event", "party", "batch", "course", "result", "marks",
        "notes", "homework", "assignment", "salary", "bonus", "leave", "holiday", "holidays",
        "soon", "early", "friend", "friends", "family", "brother", "sister",
        # Units & abbreviations
        "km", "kg", "gm", "ml", "hr", "hrs", "min", "mins", "rs", "inr", "usd", "gst", "emi", "mrp",
    }
)

_SUFFIX_DEVA: Final[tuple[tuple[str, str], ...]] = (
    ("pasun", "पासून"),
    ("paryant", "पर्यंत"),
    ("madhun", "मधून"),
    ("madhye", "मध्ये"),
    ("madhe", "मध्ये"),
    ("sathi", "साठी"),
    ("saathi", "साठी"),
    ("kadun", "कडून"),
    ("kade", "कडे"),
    ("chya", "च्या"),
    ("cha", "चा"),
    ("chi", "ची"),
    ("che", "चे"),
    ("la", "ला"),
    ("ne", "ने"),
)

_VOWEL_INIT: Final[tuple[tuple[str, str], ...]] = (
    ("aa", "आ"), ("ee", "ई"), ("ii", "ई"), ("oo", "ऊ"), ("uu", "ऊ"),
    ("ai", "ऐ"), ("ay", "ऐ"), ("au", "औ"), ("ou", "औ"),
    ("a", "अ"), ("i", "इ"), ("u", "उ"), ("e", "ए"), ("o", "ओ"),
)
_MATRA: Final[tuple[tuple[str, str], ...]] = (
    ("aa", "ा"), ("ee", "ी"), ("ii", "ी"), ("oo", "ू"), ("uu", "ू"),
    ("ai", "ै"), ("ay", "ै"), ("au", "ौ"), ("ou", "ौ"),
    ("a", ""), ("i", "ि"), ("u", "ु"), ("e", "े"), ("o", "ो"),
)
_CONSONANTS: Final[tuple[tuple[str, str], ...]] = (
    ("chh", "छ"), ("ksh", "क्ष"), ("gyn", "ज्ञ"),
    ("kh", "ख"), ("gh", "घ"), ("ch", "च"), ("jh", "झ"), ("zh", "झ"),
    ("th", "थ"), ("dh", "ध"), ("ph", "फ"), ("bh", "भ"), ("sh", "श"),
    ("k", "क"), ("g", "ग"), ("c", "क"), ("j", "ज"), ("t", "त"), ("d", "द"),
    ("n", "न"), ("p", "प"), ("f", "फ"), ("b", "ब"), ("m", "म"), ("y", "य"),
    ("r", "र"), ("l", "ल"), ("v", "व"), ("w", "व"), ("s", "स"), ("h", "ह"),
    ("z", "झ"), ("q", "क"),
)


@dataclass(frozen=True, slots=True)
class RomanizedConversion:
    """Output of deterministic Romanized-to-Devanagari conversion and plausibility checks."""

    devanagari_text: str
    recognized_ratio: float
    unknown_tokens: list[str]
    has_suspicious_oov: bool
    indic_word_count: int


_ALL_INDIC_WORDS: Final[frozenset[str]] = frozenset(_MR_WORD_MAP.keys()) | frozenset(_HI_WORD_MAP.keys())


def is_indic_lexical_word(token: str) -> bool:
    """Return True if token is a known Romanized Marathi/Hindi lexical or grammar word."""
    return token.lower() in _ALL_INDIC_WORDS


def is_plausible_indic_token(token: str) -> bool:
    """Return True if an unknown lowercase Latin word looks phonotactically plausible in Indic/Romanized text."""
    w = token.lower()
    if len(w) <= 1 or not w.isalpha():
        return False
    # Reject keyboard-smash or unpronounceable sequences (`q`/`x`, 4+ consonants in a row, zero vowels in len >= 3).
    if any(ch in w for ch in ("q", "x")):
        return False
    if not re.search(r"[aeiouy]", w) and len(w) >= 3:
        return False
    if re.search(r"(.)\1{2,}", w):
        return False
    # Allow common digraphs before counting raw consonant runs.
    simplified = re.sub(r"(chh|ksh|gyn|kh|gh|ch|jh|zh|th|dh|ph|bh|sh)", "C", w)
    if re.search(r"[^aeiou]{4,}", simplified):
        return False
    if len(w) >= 5 and (sum(1 for ch in w if ch in "aeiou") / len(w)) < 0.18:
        return False
    return True


def phonetic_to_devanagari(word: str) -> str:
    """Transliterate an unseen lowercase Romanized Indic word phonetically to Devanagari."""
    w = word.lower()
    if not re.fullmatch(r"[a-z]+", w):
        return word

    for suf, deva_suf in _SUFFIX_DEVA:
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return phonetic_to_devanagari(w[: -len(suf)]) + deva_suf

    i = 0
    out: list[str] = []
    at_start = True
    while i < len(w):
        matched_cons: tuple[str, str] | None = None
        for c_lat, c_dev in _CONSONANTS:
            if w.startswith(c_lat, i):
                matched_cons = (c_lat, c_dev)
                break
        if matched_cons is not None:
            c_lat, c_dev = matched_cons
            i += len(c_lat)
            at_start = False
            if (
                c_lat in ("n", "m")
                and i < len(w)
                and not any(w.startswith(v, i) for v, _ in _MATRA)
                and out
                and not out[-1].endswith("्")
            ):
                out.append("ं")
                continue

            matched_vow: tuple[str, str] | None = None
            for v_lat, v_mat in _MATRA:
                if w.startswith(v_lat, i):
                    matched_vow = (v_lat, v_mat)
                    break
            if matched_vow is not None:
                v_lat, v_mat = matched_vow
                i += len(v_lat)
                out.append(c_dev + v_mat)
            elif i < len(w):
                out.append(c_dev + "्")
            else:
                out.append(c_dev)
        else:
            v_table = _VOWEL_INIT if at_start else _MATRA
            matched_v: tuple[str, str] | None = None
            for v_lat, v_dev in v_table:
                if w.startswith(v_lat, i):
                    matched_v = (v_lat, v_dev)
                    break
            if matched_v is not None:
                i += len(matched_v[0])
                out.append(
                    matched_v[1]
                    if at_start
                    else ("आ" if matched_v[0] == "aa" else matched_v[1])
                )
                at_start = False
            else:
                out.append(w[i])
                i += 1
    return "".join(out)


def convert_romanized_to_devanagari(
    text: str,
    lang: LanguageCode = "mr",
) -> RomanizedConversion:
    """Convert Romanized Marathi/Hindi text cleanly into NLLB-ready Devanagari + loanwords."""
    word_map = _HI_WORD_MAP if lang == "hi" else _MR_WORD_MAP
    parts = _ENTITY_OR_DOTTED_RE.findall(text)

    out_parts: list[str] = []
    alpha_total = 0
    alpha_recognized = 0
    indic_word_count = 0
    unknown_tokens: list[str] = []
    suspicious_oov = False

    for part in parts:
        if not part.isalpha():
            out_parts.append(part)
            continue

        alpha_total += 1
        low = part.lower()

        # Context disambiguation for "is" in Hindi ("is mahine" -> "इस महीने", else English "is").
        if low == "is" and lang != "hi":
            out_parts.append(part)
            alpha_recognized += 1
            continue

        mapped = word_map.get(low)
        if mapped is not None:
            out_parts.append(mapped)
            alpha_recognized += 1
            indic_word_count += 1
            continue

        if low in _ENGLISH_WORDS:
            out_parts.append(part)
            alpha_recognized += 1
            continue

        # Preserve TitleCase proper nouns absent from closed-class Indic/English maps (e.g., Rahul, Pune, Vikram).
        if part[:1].isupper() and not part.isupper() and len(part) >= 2:
            out_parts.append(part)
            alpha_recognized += 1
            continue

        if is_plausible_indic_token(part):
            deva = phonetic_to_devanagari(low)
            out_parts.append(deva)
            indic_word_count += 1
            # Inflected known stem? Treat as recognized when productive suffix maps to a known stem.
            if any(
                len(low) > len(suf) + 2 and low.endswith(suf) and low[: -len(suf)] in word_map
                for suf, _ in _SUFFIX_DEVA
            ):
                alpha_recognized += 1
            else:
                unknown_tokens.append(part)
        else:
            out_parts.append(part)
            unknown_tokens.append(part)
            suspicious_oov = True

    joined = "".join(out_parts)
    if lang == "mr":
        # Disambiguate "बंद आहे का चालू आहे?" -> "बंद आहे की चालू आहे?" so NLLB reads "or", not "why".
        joined = re.sub(
            r"\b(आहे|होता|होती|होते)\s+का\s+(?=चालू|बंद|नाही|उघडे|उघडा|खुलं|खुले|सुरू)",
            r"\1 की ",
            joined,
        )

    ratio = round(alpha_recognized / max(1, alpha_total), 3)
    return RomanizedConversion(
        devanagari_text=joined,
        recognized_ratio=ratio,
        unknown_tokens=unknown_tokens,
        has_suspicious_oov=suspicious_oov,
        indic_word_count=indic_word_count,
    )


def repair_devanagari_from_romanized(
    romanized_text: str,
    candidate_devanagari: str,
    lang: LanguageCode = "mr",
) -> str:
    """Normalize minor vowel/halant slips in LLM transliterations when words align cleanly."""
    if not candidate_devanagari.strip() or not _DEVANAGARI_RE.search(candidate_devanagari):
        return candidate_devanagari
    word_map = _HI_WORD_MAP if lang == "hi" else _MR_WORD_MAP
    src_words = re.findall(r"[A-Za-z]+|\d+", romanized_text)
    tgt_tokens = re.findall(r"[\u0900-\u097FA-Za-z0-9]+|[^\u0900-\u097FA-Za-z0-9]+", candidate_devanagari)
    tgt_word_indices = [
        idx for idx, tok in enumerate(tgt_tokens) if re.search(r"[\u0900-\u097FA-Za-z0-9]", tok)
    ]
    if len(src_words) != len(tgt_word_indices):
        return candidate_devanagari

    updated = list(tgt_tokens)
    for src_tok, tgt_idx in zip(src_words, tgt_word_indices, strict=True):
        if src_tok.isalpha():
            mapped = word_map.get(src_tok.lower())
            if mapped and _DEVANAGARI_RE.search(updated[tgt_idx]):
                updated[tgt_idx] = mapped
    return "".join(updated)
