"""
crunch - 4 jobs sur les pages vues de Wikipedia FR (API RDD).

Soumission (depuis la machine hote) :
    docker exec crunch-spark-master /opt/spark/bin/spark-submit \
        --master spark://spark-master:7077 /work/jobs/pages_fr.py 20261101
"""
import sys
from operator import add

from pyspark import SparkConf, SparkContext

RACINE = "/work/data/pageviews"   # ./data est monte dans /work/data sur le master ET les workers
PROJETS = {"fr", "fr.m"}          # Wikipedia FR desktop + mobile, rien d'autre


def parser(ligne):
    """'fr.m Tour_Eiffel 231 0' -> [('Tour_Eiffel', 231)], ou [] si la ligne est a jeter."""
    champs = ligne.split(" ")
    if len(champs) != 4:                      # ligne malformee
        return []
    projet, page, vues, _ = champs
    if projet not in PROJETS or page == "-" or ":" in page:
        return []
    try:
        return [(page, int(vues))]
    except ValueError:                        # champ vues non numerique
        return []


def nb_mots(titre):
    """Tour_Eiffel -> 2. On ignore les morceaux vides (ex. 'A__B')."""
    return len([m for m in titre.split("_") if m])


def main():
    if len(sys.argv) != 2:
        sys.exit("usage : pages_fr.py AAAAMMJJ   (ex. 20261101)")
    jour = sys.argv[1]

    sc = SparkContext(conf=SparkConf().setAppName(f"crunch-pages-fr-{jour}"))
    sc.setLogLevel("WARN")
    if sc.master.startswith("local"):
        sc.stop()
        sys.exit("Mode local interdit : soumettre avec --master spark://spark-master:7077")

    # 24 fichiers .gz -> 24 partitions (le gzip ne se decoupe pas)
    lignes = sc.textFile(f"{RACINE}/{jour}/pageviews-{jour}-*.gz")

    # (page, vues) filtres, puis somme desktop + mobile + 24 heures
    # -> une seule ligne par article. On met en cache : les 4 jobs repartent de la.
    vues_par_page = lignes.flatMap(parser).reduceByKey(add).cache()

    # Q1 - pages distinctes : apres reduceByKey, chaque cle est unique
    q1 = vues_par_page.count()

    # Q2 - total des vues
    q2 = vues_par_page.values().sum()

    # Q3 - top 10 (takeOrdered evite de trier tout le RDD)
    q3 = vues_par_page.takeOrdered(10, key=lambda kv: (-kv[1], kv[0]))

    # Q4 - vues totales par nombre de mots du titre
    q4 = (vues_par_page
          .map(lambda kv: (nb_mots(kv[0]), kv[1]))
          .reduceByKey(add)
          .sortByKey()
          .collect())

    print(f"\n===== Wikipedia FR - {jour} =====")
    print(f"Q1 - pages distinctes : {q1:,}".replace(",", " "))
    print(f"Q2 - vues totales     : {q2:,}".replace(",", " "))
    print("Q3 - top 10 des articles :")
    for rang, (page, vues) in enumerate(q3, 1):
        print(f"  {rang:>2}. {page:<45} " + f"{vues:>10,}".replace(",", " "))
    print("Q4 - vues par nombre de mots du titre :")
    for mots, vues in q4:
        print(f"  {mots:>3} mot(s) : {vues:>14,}".replace(",", " "))

    sc.stop()


if __name__ == "__main__":
    main()
