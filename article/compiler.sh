#!/bin/sh
# Compile les deux versions. Sur une installation TeX complète (ou Overleaf),
# « xelatex » suffit ; ici on utilise un format local qui ajoute la césure française.
FMT=""; [ -f /tmp/fmt/xelatex.fmt ] && FMT="-fmt=/tmp/fmt/xelatex"
for f in ${ONLY:-article_1colonne article_2colonnes article_en_1column article_en_2columns}; do
  xelatex $FMT -interaction=nonstopmode $f.tex > /dev/null
  xelatex $FMT -interaction=nonstopmode $f.tex > $f.compil.log
done
