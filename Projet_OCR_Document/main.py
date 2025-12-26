import cv2
import os
import argparse
from scripts.warping import redresser_document
from scripts.ocr import traiter_ocr_hierarchique

def traiter_image(image_path, output_dir):
    filename = os.path.basename(image_path)
    name, ext = os.path.splitext(filename)
    
    print(f"--- Traitement de : {filename} ---")

    # 1. Chargement direct (pas de redressement pour éviter altération taille/police)
    print("1. Chargement de l'image (sans redressement)...")
    # warped = redresser_document(image_path) # Désactivé à la demande
    warped = cv2.imread(image_path)
    
    if warped is None:
        print("Erreur critique: Impossible de charger l'image.")
        return

    warped_path = image_path # On utilise l'image originale
    # warped_path = os.path.join(output_dir, f"{name}_original{ext}")
    # cv2.imwrite(warped_path, warped)
    # print(f"   Image utilisée : {warped_path}")

    # 2. Analyse Complète (Lignes -> Mots -> Lettres)
    # 2. Analyse Complète (Lignes -> Mots -> Lettres)
    print("2. Analyse Hiérarchique et Lecture (OCR)...")
    texte, vis_lines, vis_words, vis_chars = traiter_ocr_hierarchique(warped_path)
    
    # Sauvegarde des 3 visualisations séparées
    if vis_lines is not None:
        path_l = os.path.join(output_dir, f"{name}_analyse_lignes{ext}")
        cv2.imwrite(path_l, vis_lines)
        print(f"   Image Lignes sauvegardée : {path_l}")

    if vis_words is not None:
        path_w = os.path.join(output_dir, f"{name}_analyse_mots{ext}")
        cv2.imwrite(path_w, vis_words)
        print(f"   Image Mots sauvegardée : {path_w}")

    if vis_chars is not None:
        path_c = os.path.join(output_dir, f"{name}_analyse_lettres{ext}")
        cv2.imwrite(path_c, vis_chars)
        print(f"   Image Lettres sauvegardée : {path_c}")
    
    # 3. Résultat Texte
    if texte:
        txt_path = os.path.join(output_dir, f"{name}_texte.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(texte)
        
        print("--- Résultat OCR (Complet) ---")
        print(texte)
        print("------------------------------")
        print(f"Texte complet sauvegardé dans : {txt_path}\n")
    else:
        print("Aucun texte détecté.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Projet OCR Document - Lecture automatique")
    parser.add_argument("--image", type=str, help="Chemin vers une image spécifique")
    parser.add_argument("--input_dir", type=str, default="images_entree", help="Dossier d'entrée")
    parser.add_argument("--output_dir", type=str, default="images_sorties", help="Dossier de sortie")

    args = parser.parse_args()

    # Obtenir le chemin absolu du dossier où se trouve le script
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Résoudre les chemins d'entrée et de sortie en absolu s'ils ne le sont pas déjà
    if not os.path.isabs(args.input_dir):
        args.input_dir = os.path.join(script_dir, args.input_dir)
        
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(script_dir, args.output_dir)

    # Création du dossier de sortie s'il n'existe pas
    if not os.path.exists(args.output_dir):
        # os.makedirs(args.output_dir) # Use exist_ok=True usually, but let's stick to simple logic
        try:
            os.makedirs(args.output_dir)
        except OSError:
            pass

    if args.image:
        traiter_image(args.image, args.output_dir)
    else:
        # Mode interactif : Lister les images et demander à l'utilisateur
        if not os.path.exists(args.input_dir):
            print(f"Le dossier {args.input_dir} n'existe pas.")
        else:
            files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            
            if not files:
                print(f"Aucune image trouvée dans {args.input_dir}")
            else:
                print(f"\nImages disponibles dans '{args.input_dir}' :")
                for idx, fs in enumerate(files):
                    print(f"  [{idx + 1}] {fs}")
                
                print("\nComment a été choisie l'image ? C'est vous qui décidez maintenant !")
                choix = input("Entrez le numéro de l'image à traiter (ou 'tous' pour toutes les images) : ").strip().lower()

                if choix == 'tous':
                    for file in files:
                        path = os.path.join(args.input_dir, file)
                        traiter_image(path, args.output_dir)
                else:
                    try:
                        idx_choisi = int(choix) - 1
                        if 0 <= idx_choisi < len(files):
                            target_file = files[idx_choisi]
                            path = os.path.join(args.input_dir, target_file)
                            traiter_image(path, args.output_dir)
                        else:
                            print("Numéro invalide.")
                    except ValueError:
                        print("Entrée invalide (entrez un numéro ou 'tous').")
