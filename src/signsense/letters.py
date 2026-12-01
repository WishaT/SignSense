"""The 40 Urdu letters of UAlpha40: dataset class number, folder name, Urdu character, static or dynamic.

Class numbers come from the dataset's own file names (s0254-38hamza-...), which follow Urdu alphabet order.
Characters are Urdu code points (ک U+06A9, ی U+06CC, ہ U+06C1, ھ U+06BE, ے U+06D2, ں U+06BA),
never the Arabic look-alikes (ك ي ه)."""

# (number, folder name in the dataset, Urdu character, dynamic?)
LETTERS = [
    (1, 'Alifmad', 'آ', True), (2, 'Alif', 'ا', False), (3, 'Bay', 'ب', False), (4, 'Pay', 'پ', False),
    (5, 'Tay', 'ت', False), (6, 'Taay', 'ٹ', False), (7, 'Say', 'ث', False), (8, 'Jeem', 'ج', True),
    (9, 'Chay', 'چ', False), (10, '1-Hay', 'ح', False), (11, 'Khay', 'خ', False), (12, 'Dal', 'د', False),
    (13, 'Daal', 'ڈ', False), (14, 'Zaal', 'ذ', False), (15, 'Ray', 'ر', False), (16, 'Aray', 'ڑ', True),
    (17, 'Zay', 'ز', False), (18, 'Zaey', 'ژ', False), (19, 'Seen', 'س', False), (20, 'Sheen', 'ش', False),
    (21, 'Suad', 'ص', False), (22, 'Zuad', 'ض', False), (23, 'Tuey', 'ط', False), (24, 'Zuey', 'ظ', False),
    (25, 'Ain', 'ع', False), (26, 'Ghain', 'غ', False), (27, 'Fay', 'ف', False), (28, 'Kaf', 'ق', False),
    (29, 'Kiaf', 'ک', False), (30, 'Gaaf', 'گ', False), (31, 'Lam', 'ل', False), (32, 'Meem', 'م', False),
    (33, 'Nuun', 'ن', False), (34, 'Nuungh', 'ں', False), (35, 'Wao', 'و', False), (36, '2-Hay', 'ہ', True),
    (37, 'Dochahay', 'ھ', False), (38, 'Hamza', 'ء', False), (39, 'Cyeh', 'ی', False), (40, 'Byeh', 'ے', False),
]

# Readable romanised names for reports and the UI (dataset folder names kept as class ids)
DISPLAY = {'Alifmad': 'Alif madd', '1-Hay': 'Hay (Hay-e-hutti)', '2-Hay': 'Hay (Gol hay)', 'Dochahay': 'Do-chashmi hay',
           'Kaf': 'Qaaf', 'Kiaf': 'Kaaf', 'Nuungh': 'Noon ghunna', 'Cyeh': 'Choti yay', 'Byeh': 'Bari yay',
           'Suad': 'Swad', 'Zuad': 'Zwad', 'Tuey': 'Toay', 'Zuey': 'Zoay', 'Dal': 'Daal', 'Daal': 'Ddaal',
           'Tay': 'Tay', 'Taay': 'Ttay', 'Ray': 'Ray', 'Aray': 'Rray', 'Zaey': 'Zhay'}

NUM = {f: n for n, f, _, _ in LETTERS}
CHAR = {f: c for _, f, c, _ in LETTERS}
FOLDER_BY_NUM = {n: f for n, f, _, _ in LETTERS}
STATIC = [f for _, f, _, d in LETTERS if not d]          # 36, in alphabet order
DYNAMIC = [f for _, f, _, d in LETTERS if d]             # Alifmad, Jeem, Aray, 2-Hay
ALL = [f for _, f, _, _ in LETTERS]
ALPHABET = set(CHAR.values())


def display(folder):
    return DISPLAY.get(folder, folder)
