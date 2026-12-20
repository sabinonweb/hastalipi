"""Write website/assets/lexicon.json: Nepali district, city and personal names with their hand-sign letters."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hastalipi.spelling import LEXICON_FILE, to_letters  # noqa: E402

PLACES = """ताप्लेजुङ पाँचथर इलाम झापा मोरङ सुनसरी धनकुटा तेह्रथुम भोजपुर सङ्खुवासभा सोलुखुम्बु ओखलढुङ्गा
खोटाङ उदयपुर सप्तरी सिराहा धनुषा महोत्तरी सर्लाही सिन्धुली रामेछाप दोलखा सिन्धुपाल्चोक रसुवा धादिङ नुवाकोट
काठमाडौँ भक्तपुर ललितपुर काभ्रेपलाञ्चोक मकवानपुर रौतहट बारा पर्सा चितवन गोरखा लमजुङ तनहुँ स्याङ्जा कास्की
मनाङ मुस्ताङ म्याग्दी पर्वत बाग्लुङ गुल्मी पाल्पा नवलपरासी रुपन्देही कपिलवस्तु अर्घाखाँची प्यूठान रोल्पा रुकुम
सल्यान दाङ बाँके बर्दिया सुर्खेत दैलेख जाजरकोट डोल्पा जुम्ला कालिकोट मुगु हुम्ला बाजुरा बझाङ अछाम डोटी कैलाली
कञ्चनपुर डडेलधुरा बैतडी दार्चुला
पोखरा बुटवल धरान विराटनगर जनकपुर नेपालगञ्ज धनगढी नेपाल सगरमाथा""".split()
NAMES = "थापा गुरुङ राम सीता हरि कृष्ण माया पूजा सागर किरण सुनिल मिना रमेश गीता".split()

words = [dict(word=w, letters=to_letters(w), kind=kind)
         for kind, group in (("place", PLACES), ("name", NAMES)) for w in group]
assert len({w["word"] for w in words}) == len(words), "duplicate word"
LEXICON_FILE.write_text(json.dumps(words, ensure_ascii=False, indent=0), encoding="utf-8")
print(len(words), "words ->", LEXICON_FILE.relative_to(ROOT))
