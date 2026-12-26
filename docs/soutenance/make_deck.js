// Diaporama de soutenance (PowerPoint) du projet vision.
// Usage : node docs/soutenance/make_deck.js   (pptxgenjs requis : npm install pptxgenjs)
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const IMG = (name) => path.join(ROOT, "docs", "images", name);
const LOGO_ICON = path.join(ROOT, "frontend", "assets", "logo_icone.png");
const LOGO_DARK = path.join(ROOT, "frontend", "assets", "logo_sombre.png");      // 4,017 : 1
const LOGO_EMSI = path.join(ROOT, "docs", "images", "logos", "emsi_blanc.png");  // 4,532 : 1
const OUT = path.join(__dirname, "soutenance_projet_vision.pptx");

const NAVY = "0B1020", CARD = "141B2E", VIOLET = "7C5CFF", CYAN = "22D3EE",
  WHITE = "FFFFFF", TEXT = "E6E9F2", MUTED = "94A3B8", GREEN = "34D399", AMBER = "FBBF24";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.author = "Yahya Baid, Wenn Bouka, Ahmed Raoui";
pres.title = "Projet vision : analyse d'un point de vente";
pres.theme = { headFontFace: "Calibri", bodyFontFace: "Calibri" };

pres.defineSlideMaster({
  title: "CONTENU",
  background: { color: NAVY },
  objects: [
    { image: { x: 0.6, y: 6.98, w: 0.32, h: 0.32, path: LOGO_ICON, altText: "Logo du projet" } },
    { text: { text: "Projet vision · EMSI · encadrement : Houda Orchi", options: {
      x: 1.0, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: MUTED, isTextBox: true } } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: MUTED },
  placeholders: [],
});

function title(slide, kicker, text) {
  slide.addText(kicker.toUpperCase(), { x: 0.6, y: 0.4, w: 12, h: 0.35, fontSize: 13, bold: true,
    color: CYAN, charSpacing: 3, margin: 0, isTextBox: true });
  slide.addText(text, { x: 0.6, y: 0.75, w: 12.1, h: 0.85, fontSize: 34, bold: true, color: WHITE,
    margin: 0, isTextBox: true });
}

function card(slide, x, y, w, h, head, body, accent = VIOLET) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12,
    fill: { color: CARD }, line: { color: "27304A", width: 1 } });
  slide.addShape(pres.shapes.OVAL, { x: x + 0.3, y: y + 0.3, w: 0.42, h: 0.42, fill: { color: accent } });
  slide.addText(head, { x: x + 0.85, y: y + 0.25, w: w - 1.1, h: 0.5, fontSize: 18, bold: true,
    color: WHITE, margin: 0, valign: "middle", isTextBox: true });
  slide.addText(body, { x: x + 0.3, y: y + 0.95, w: w - 0.6, h: h - 1.15, fontSize: 16, color: TEXT,
    margin: 0, valign: "top", paraSpaceAfter: 10, isTextBox: true });
}

function bullets(items) {
  return items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } }));
}

function stat(slide, x, y, w, value, label, color = VIOLET) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.7, rectRadius: 0.12,
    fill: { color: CARD }, line: { color: "27304A", width: 1 } });
  slide.addText(value, { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: 0.9, fontSize: 40, bold: true,
    color, margin: 0, isTextBox: true });
  slide.addText(label, { x: x + 0.25, y: y + 1.05, w: w - 0.5, h: 0.55, fontSize: 13, color: MUTED,
    margin: 0, isTextBox: true });
}

function steps(slide, y, items, color) {
  const w = 2.3, gap = 0.15;
  items.forEach(([name, detail], i) => {
    const x = 0.6 + i * (w + gap);
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.5, rectRadius: 0.1,
      fill: { color: CARD }, line: { color: "27304A", width: 1 } });
    slide.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.2, w: 0.38, h: 0.38, fill: { color } });
    slide.addText(String(i + 1), { x: x + 0.2, y: y + 0.2, w: 0.38, h: 0.38, fontSize: 13, bold: true,
      color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true });
    slide.addText(name, { x: x + 0.68, y: y + 0.18, w: w - 0.8, h: 0.42, fontSize: 15, bold: true,
      color: WHITE, margin: 0, valign: "middle", isTextBox: true });
    slide.addText(detail, { x: x + 0.2, y: y + 0.7, w: w - 0.4, h: 0.72, fontSize: 12, color: TEXT,
      margin: 0, valign: "top", isTextBox: true });
  });
}

const chartStyle = (titleText) => ({
  showTitle: true, title: titleText, titleColor: WHITE, titleFontSize: 14, titleFontFace: "+mn-lt",
  showValue: true, dataLabelPosition: "outEnd", dataLabelColor: WHITE, dataLabelFontSize: 12,
  dataLabelFontFace: "+mn-lt", catAxisLabelColor: TEXT, valAxisLabelColor: MUTED,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12,
  valAxisLabelFontSize: 11, valGridLine: { color: "27304A", size: 0.5 }, catGridLine: { style: "none" },
  showLegend: false, valAxisMinVal: 0, valAxisMaxVal: 1,
});

// 1. Titre ----------------------------------------------------------------
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ sectionTitle: "Introduction" });
s.background = { color: NAVY };
s.addShape(pres.shapes.OVAL, { x: 9.2, y: -1.6, w: 5.5, h: 5.5, fill: { color: VIOLET, transparency: 78 } });
s.addShape(pres.shapes.OVAL, { x: -2.4, y: 6.4, w: 4.2, h: 4.2, fill: { color: CYAN, transparency: 85 } });
s.addText("VISION PAR ORDINATEUR · POINT DE VENTE", { x: 0.8, y: 2.0, w: 11, h: 0.4, fontSize: 14,
  bold: true, color: CYAN, charSpacing: 3, margin: 0, isTextBox: true });
s.addText("Analyser un magasin avec une simple caméra", { x: 0.8, y: 2.45, w: 11.5, h: 1.4,
  fontSize: 44, bold: true, color: WHITE, margin: 0, isTextBox: true });
s.addText("Compter les clients, mesurer leur présence, reconnaître ceux qui reviennent, et lire les tickets de caisse — sur un PC ordinaire, sans GPU ni service en ligne.",
  { x: 0.8, y: 3.9, w: 10.5, h: 0.9, fontSize: 18, color: TEXT, margin: 0, isTextBox: true });
s.addImage({ path: LOGO_EMSI, x: 0.8, y: 0.6, w: 3.4, h: 0.75, altText: "Logo de l'EMSI" });
s.addImage({ path: LOGO_DARK, x: 9.0, y: 0.62, w: 2.9, h: 0.72, altText: "Logo Projet Vision" });
s.addText("Yahya Baid · Wenn Bouka · Ahmed Raoui", { x: 0.8, y: 5.45, w: 9, h: 0.4, fontSize: 18, bold: true,
  color: WHITE, margin: 0, isTextBox: true });
s.addText("Encadrement : Houda Orchi · École Marocaine des Sciences de l'Ingénieur · 2026", { x: 0.8, y: 5.9,
  w: 11, h: 0.4, fontSize: 15, color: MUTED, margin: 0, isTextBox: true });
s.addNotes("Présenter le but en une phrase : une caméra et un PC suffisent pour savoir combien de clients passent, combien de temps ils restent, et pour lire automatiquement les tickets.");

// 2. Problème ---------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Introduction" });
title(s, "Le besoin", "Deux questions d'un commerçant, deux outils");
card(s, 0.6, 1.9, 5.9, 4.6, "Combien de clients, combien de temps ?", bullets([
  "Personnes distinctes et maximum simultané",
  "Temps de présence par personne",
  "Un client qui revient garde son numéro",
  "Webcam en direct, vidéo ou photo",
]));
card(s, 6.85, 1.9, 5.9, 4.6, "Que disent les tickets ?", bullets([
  "Société, date, adresse, total, TVA, paiement",
  "Liste des articles",
  "Contrôle : articles = total, espèces − monnaie = total",
  "Photo, scan ou PDF",
]), CYAN);
s.addNotes("Deux applications indépendantes réunies dans une seule interface web locale.");

// 3. Architecture --------------------------------------------------------------
pres.addSection({ title: "Méthode" });
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
title(s, "Architecture", "Back-end et front-end séparés");
s.addText("Suivi des clients", { x: 0.6, y: 1.85, w: 6, h: 0.35, fontSize: 16, bold: true, color: VIOLET,
  margin: 0, isTextBox: true });
steps(s, 2.25, [["Détection", "YuNet : visages et 5 points clés"], ["Suivi", "KCF + filtre de Kalman"],
  ["Association", "algorithme hongrois (IoU + apparence)"], ["Empreinte", "SFace : 128 nombres par visage"],
  ["Identité", "même empreinte = même numéro"]], VIOLET);
s.addText("Lecture des tickets", { x: 0.6, y: 4.1, w: 6, h: 0.35, fontSize: 16, bold: true, color: CYAN,
  margin: 0, isTextBox: true });
steps(s, 4.5, [["Prétraitement", "agrandissement, débruitage, redressement"], ["OCR", "Tesseract, ligne par ligne"],
  ["Règles", "mots-clés, formats de date et de montant"], ["Classifieur", "filet de sécurité appris sur SROIE"],
  ["Contrôle", "trois sources pour le total"]], "0891B2");
s.addText([
  { text: "backend/", options: { bold: true, color: WHITE } },
  { text: " : les deux moteurs, utilisables seuls en ligne de commande   ·   " },
  { text: "frontend/", options: { bold: true, color: WHITE } },
  { text: " : l'interface web, qui appelle les moteurs et lit leurs fichiers" },
], { x: 0.6, y: 6.2, w: 12.1, h: 0.4, fontSize: 14, color: MUTED, margin: 0, isTextBox: true });
s.addNotes("Back-end : backend/face_tracking et backend/ocr_extraction, chacun avec son main.py, sa configuration et ses tests. Front-end : frontend/, l'interface Streamlit, qui appelle les moteurs par leur main.py et lit leurs fichiers de sortie.");

// 4. Suivi -------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
title(s, "Suivi des clients", "Un numéro par personne, retrouvé au retour");
s.addImage({ path: IMG("suivi_reid.jpg"), x: 0.6, y: 1.9, w: 7.2, h: 4.05, rounding: false,
  altText: "Suivi de deux visages publics : la personne 2 sort puis revient avec le même numéro" });
card(s, 8.15, 1.9, 4.6, 4.05, "Comment", bullets([
  "Un nouveau visage est « à l'essai » une seconde (orange)",
  "Confirmé, il reçoit le numéro suivant, sans trou",
  "Perdu, il reste 90 images en mémoire",
  "Il revient : empreinte SFace comparée, numéro repris (0,95)",
]));
s.addNotes("Montrer la vidéo de démonstration : la personne 2 sort de l'image et revient en numéro 2.");

// 5. Résultats suivi --------------------------------------------------------------
pres.addSection({ title: "Résultats" });
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Résultats" });
title(s, "Résultats du suivi", "Chaque composant compte : mesuré sur vidéo réelle annotée");
s.addChart(pres.charts.BAR, [{ name: "IDF1", labels: ["Système complet", "Sans recollage",
  "Sans ré-identification", "Couleurs au lieu de SFace"], values: [0.74, 0.675, 0.541, 0.438] }],
  { x: 0.6, y: 1.9, w: 7.6, h: 4.7, barDir: "bar", chartColors: [VIOLET], valAxisLabelFormatCode: "0.00",
    dataLabelFormatCode: "0.00", ...chartStyle("IDF1 (identités justes, 1 = parfait)"), catAxisOrientation: "maxMin" });
stat(s, 8.55, 1.9, 4.2, "0,74", "IDF1 du système complet (MOTA 0,87)");
stat(s, 8.55, 3.75, 4.2, "14 → 3", "personnes comptées sans / avec ré-identification", CYAN);
s.addText("Vérité terrain annotée image par image : 4 personnes réelles, 15 images/s sur processeur.",
  { x: 8.55, y: 5.6, w: 4.2, h: 0.9, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
s.addNotes("Ablation : on retire chaque brique une à une. Sans ré-identification, une même personne reçoit un nouveau numéro à chaque retour.");

// 6. OCR -------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Résultats" });
title(s, "Lecture de tickets", "Du ticket à la fiche, vérifiée par le calcul");
s.addImage({ path: IMG("exemple_ocr.png"), x: 0.6, y: 1.9, w: 7.6, h: 4.275,
  altText: "Ticket généré et fiche extraite : société, date, total 27,60 euros" });
card(s, 8.55, 1.9, 4.2, 4.275, "Trois sources pour le total", bullets([
  "La ligne « TOTAL A PAYER »",
  "Espèces − monnaie rendue",
  "La somme des articles",
  "Désaccord : la troisième tranche ; sinon, relecture avec d'autres réglages",
]), CYAN);
s.addNotes("Exemple réel : un ticket Carrefour de 387 x 516 pixels envoyé par WhatsApp. Avant : rien. Après : Carrefour, 13/12/2023, 35,69 €, TVA 1,61, espèces.");

// 7. Résultats OCR ------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Résultats" });
title(s, "Résultats de l'OCR", "Mesuré sur 200 tickets réels et 36 tickets français générés");
s.addChart(pres.charts.BAR, [{ name: "SROIE", labels: ["Date", "Total", "Société", "Adresse"],
  values: [0.95, 0.89, 0.76, 0.54] }], { x: 0.6, y: 1.9, w: 6.0, h: 4.7, barDir: "col",
  chartColors: [VIOLET], valAxisLabelFormatCode: "0%", dataLabelFormatCode: "0%",
  ...chartStyle("200 tickets réels (SROIE)") });
s.addChart(pres.charts.BAR, [{ name: "WhatsApp", labels: ["Société", "Date", "Total", "Paiement"],
  values: [1.0, 0.83, 0.92, 1.0] }], { x: 6.85, y: 1.9, w: 5.9, h: 4.7, barDir: "col",
  chartColors: [CYAN], valAxisLabelFormatCode: "0%", dataLabelFormatCode: "0%",
  ...chartStyle("Images WhatsApp très compressées") });
s.addNotes("Sur les images compressées, la date passe de 17 % à 83 % grâce à la réparation des chiffres confondus avec 0 ; une date ambiguë est laissée vide plutôt que fausse.");

// 8. Interface ---------------------------------------------------------------------
pres.addSection({ title: "Produit" });
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Produit" });
title(s, "L'interface", "Une application web locale en cinq pages");
s.addImage({ path: IMG("ecrans/accueil_haut.jpg"), x: 0.6, y: 1.9, w: 5.8, h: 4.75,
  altText: "Page d'accueil de l'interface web, avec les cinq pages en haut" });
card(s, 6.75, 1.9, 6.0, 4.75, "Accueil · Clients · Tickets · Bilan · Résultats", bullets([
  "Tableau de bord : personnes, présence, zones chaudes",
  "Bilan : taux de conversion et panier moyen",
  "Fiche de ticket : total en grand, barre de confiance par champ",
  "Webcam en direct, vidéo, photo, PDF ; exports CSV, JSON, MP4",
]));
s.addNotes("Démonstration en direct : lancer la webcam, puis lire un ticket, puis ouvrir le Bilan (bouton Exemple : 40 % de conversion).");

// 9. Nouvelles fonctions ------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Produit" });
title(s, "Pour le commerçant", "Entrées, historique, démo en un clic");
s.addImage({ path: IMG("ligne_floutage.png"), x: 0.6, y: 1.9, w: 5.6, h: 3.15,
  altText: "Vidéo de démonstration avec la ligne de comptage cyan et les visages pixellisés" });
s.addText("Ligne de comptage : 2 entrées, 1 sortie (exact) · visages floutés", { x: 0.6, y: 5.15, w: 5.6,
  h: 0.4, fontSize: 12, color: MUTED, margin: 0, isTextBox: true });
card(s, 6.5, 1.9, 6.25, 4.75, "Sept fonctions ajoutées", bullets([
  "Entrées et sorties à une ligne virtuelle",
  "Floutage automatique des visages exportés",
  "Historique SQLite : bilan par jour, export Excel",
  "Affluence par heure et heure de pointe",
  "Tickets marocains : arabe, dirham (MAD)",
  "Démo en un clic : vidéo + 12 tickets + bilan",
  "Thème clair ou sombre, version téléphone",
]), CYAN);
s.addNotes("Montrer le bouton Démo en un clic de l'accueil : en une minute, la vidéo est analysée, les 12 tickets lus et le bilan s'ouvre avec une semaine d'historique d'exemple (affluence par heure).");

// 10. Qualité ------------------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Produit" });
title(s, "Qualité logicielle", "Testé, reproductible, documenté");
stat(s, 0.6, 1.9, 2.9, "178", "tests automatiques (visages, OCR, interface)");
stat(s, 3.75, 1.9, 2.9, "CI", "GitHub Actions à chaque push", CYAN);
stat(s, 6.9, 1.9, 2.9, "Docker", "installation en une commande", GREEN);
stat(s, 10.05, 1.9, 2.7, "MIT", "licence libre", AMBER);
card(s, 0.6, 3.9, 12.15, 2.7, "Méthode de travail", bullets([
  "Chaque amélioration est mesurée (SROIE, vidéos annotées, tickets générés) avant d'être gardée",
  "Une régression mesurée est corrigée ou la modification est abandonnée",
  "Documentation complète : README par application, configuration commentée",
]));
s.addNotes("Exemple : une règle d'arbitrage du total faisait perdre 2 points sur SROIE ; elle a été corrigée jusqu'à retrouver 0,89.");

// 11. Vie privée et limites --------------------------------------------------------------
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Produit" });
title(s, "Vie privée et limites", "Ce que le système fait, et ne fait pas");
card(s, 0.6, 1.9, 5.9, 4.6, "Vie privée", bullets([
  "Tout le calcul reste sur l'ordinateur",
  "Empreintes de visage en mémoire seulement",
  "Aucune vidéo enregistrée par défaut ; visages floutables",
  "En magasin : informer les clients, RGPD (donnée biométrique)",
]), GREEN);
card(s, 6.85, 1.9, 5.9, 4.6, "Limites", bullets([
  "Visage de profil ou très lointain : nouveau numéro possible",
  "OCR : texte imprimé ; arabe en option, moins fiable",
  "Image très compressée : chiffres parfois illisibles",
  "Adresse exacte mot pour mot : 54 %",
]), AMBER);
s.addNotes("Être honnête sur les limites montre que les résultats sont mesurés, pas choisis.");

// 12. Conclusion ---------------------------------------------------------------------
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ sectionTitle: "Conclusion" });
s.background = { color: NAVY };
s.addShape(pres.shapes.OVAL, { x: 9.5, y: 3.8, w: 5, h: 5, fill: { color: VIOLET, transparency: 80 } });
s.addText("CONCLUSION", { x: 0.8, y: 1.2, w: 8, h: 0.4, fontSize: 14, bold: true, color: CYAN,
  charSpacing: 3, margin: 0, isTextBox: true });
s.addText("Une caméra et un PC suffisent", { x: 0.8, y: 1.6, w: 11, h: 1.0, fontSize: 40, bold: true,
  color: WHITE, margin: 0, isTextBox: true });
s.addText(bullets([
  "Suivi : IDF1 0,74 sur vidéo réelle, une personne = un numéro",
  "OCR : total juste à 89 % sur 200 tickets réels, 100 % sur photos de tickets français",
  "Nouveau : zones chaudes et taux de conversion des clients",
]), { x: 0.8, y: 3.0, w: 10.5, h: 2.2, fontSize: 18, color: TEXT, margin: 0, paraSpaceAfter: 10,
  isTextBox: true });
s.addText("Merci — questions ?", { x: 0.8, y: 5.4, w: 8, h: 0.6, fontSize: 24, bold: true, color: VIOLET,
  margin: 0, isTextBox: true });
s.addImage({ path: LOGO_EMSI, x: 0.8, y: 6.35, w: 2.7, h: 0.6, altText: "Logo de l'EMSI" });
s.addText("Yahya Baid · Wenn Bouka · Ahmed Raoui — encadrement : Houda Orchi", { x: 3.8, y: 6.45, w: 8,
  h: 0.4, fontSize: 13, color: MUTED, margin: 0, isTextBox: true });
s.addNotes("Conclure sur les chiffres mesurés et ouvrir sur les perspectives.");

pres.writeFile({ fileName: OUT }).then((file) => console.log("Ecrit :", file));
