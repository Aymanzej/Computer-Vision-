import os
import cv2
import argparse
import sys
import time

# Import interne
from scripts.warping import redresser_document
from scripts.ocr import traiter_ocr_hierarchique

# --- UI CONSTANTS & UTILS ---
class C:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_banner():
    print(C.CYAN + C.BOLD)
    print(r"""
   ___  ___ ___    _   _ ___ ___ ___  _  _ 
  / _ \/ __| _ \  | | | |_ _/ __|_ _|/ \| |
 | (_) | (__|   /  | |_| || |\__ \| || .` |
  \___/ \___|_|_\   \___/|___|___/___|_|\_|
    ADVANCED DOCUMENT INTELLIGENCE AGENT
    """ + C.ENDC)
    print(C.BLUE + "   [ v2.0.4 - Computer Vision Expert Mode ]" + C.ENDC)
    print("-" * 60)

def print_step(step_name, detail=""):
    timestamp = time.strftime("%H:%M:%S")
    print(f"{C.HEADER}[{timestamp}] {C.BOLD}{step_name:<20}{C.ENDC} : {detail}")
    time.sleep(0.1) # Simu process

def print_success(msg):
    print(f"   {C.GREEN}✔ {msg}{C.ENDC}")

def print_metric(label, value, unit=""):
    print(f"   | {label:<20} : {C.CYAN}{value} {unit}{C.ENDC}")

# --- MAIN ---
def main(image_path=None):
    os.system('cls' if os.name == 'nt' else 'clear')
    print_banner()

    # --- 0. SETUP ---
    # Utilisation du chemin absolu basé sur l'emplacement du script
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(base_dir, "images_entree")
    output_dir = os.path.join(base_dir, "images_sorties")
    
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(input_dir):
        # Fallback pour création ou erreur explicite
        try:
            os.makedirs(input_dir)
            print(f"{C.WARNING}Dossier '{input_dir}' créé (était absent).{C.ENDC}")
        except:
             pass

    if not image_path:
        print_step("INIT", f"Scanning {input_dir}...")
        try:
            files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp'))]
        except FileNotFoundError:
            print(f"{C.FAIL}Erreur: Dossier '{input_dir}' introuvable.{C.ENDC}")
            return

        if not files:
            print(f"{C.WARNING}Aucune image trouvée.{C.ENDC}")
            return

        print(f"\n{C.UNDERLINE}Documents disponibles :{C.ENDC}")
        for i, f in enumerate(files):
            print(f"  {C.BOLD}[{i+1}]{C.ENDC} {f}")
        
        print("-" * 30)
        choice = input(f"{C.CYAN}>> Sélectionner ID (ou 'tous') : {C.ENDC}")
        
        if choice.lower() == 'tous':
             selected_files = files
        else:
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(files):
                    selected_files = [files[idx]]
                else:
                    print(f"{C.FAIL}Selection invalide.{C.ENDC}")
                    return
            except ValueError:
                print(f"{C.FAIL}Entrée invalide.{C.ENDC}")
                return
    else:
        selected_files = [os.path.basename(image_path)]
        # Si path complet fourni, s'assurer qu'on le trouve
        if not os.path.exists(image_path) and os.path.exists(os.path.join(input_dir, image_path)):
             pass # ok
        elif os.path.exists(image_path):
             # Cas path absolu ou relatif hors dossier
             input_dir = os.path.dirname(image_path)
             selected_files = [os.path.basename(image_path)]

    # --- PROCESS ---
    for f_name in selected_files:
        full_path = os.path.join(input_dir, f_name)
        print("\n" + "="*60)
        print(f" {C.BOLD}PROCESSING TARGET : {f_name}{C.ENDC}")
        print("="*60 + "\n")
        
        name, ext = os.path.splitext(f_name)

        # 1. WARPING
        print_step("PRE-PROCESSING", "Loading & Geometric Analysis...")
        # Appel warped avec details
        res_warping = redresser_document(full_path, output_path=None, return_details=True)
        
        if res_warping is None or res_warping[0] is None:
            print(f"{C.FAIL}CRITICAL ERROR: Failed to load image.{C.ENDC}")
            continue

        warped_img, geo_meta = res_warping
        
        # Save Warped
        save_path_warped = os.path.join(output_dir, f"{name}_ocr_input{ext}")
        cv2.imwrite(save_path_warped, warped_img)
        print_success(f"Geometric Correction Applied. Skew: {geo_meta.get('angle_detecte',0):.2f}°")

        # 2. OCR ANALYTICS
        print_step("OCR ENGINE", "Hierarchical Segmentation (Split&Merge)...")
        
        # NOTE: ocr.py returns 7 values now
        # text, vis_lines, vis_words, vis_points, vis_blocks, vis_reconstruct, metrics
        # On passe geo_metadata pour le rapport texte inclus
        texte, vis_lines, vis_words, vis_points, vis_blocks, vis_reconstruct, metrics = traiter_ocr_hierarchique(
            save_path_warped, output_dir=output_dir, geo_metadata=geo_meta
        )

        print_success(f"Segmentation Complete. Regions: {metrics.get('regions_count',0)}")
        print_step("TEXT RECONSTRUCTION", "Layout Synthesis & Export...")

        # 3. EXPORT VISUALS
        if vis_blocks is not None: cv2.imwrite(os.path.join(output_dir, f"{name}_vis_regions{ext}"), vis_blocks)
        if vis_lines is not None: cv2.imwrite(os.path.join(output_dir, f"{name}_vis_lines{ext}"), vis_lines)
        if vis_words is not None: cv2.imwrite(os.path.join(output_dir, f"{name}_vis_words{ext}"), vis_words)
        if vis_points is not None: cv2.imwrite(os.path.join(output_dir, f"{name}_vis_keypoints{ext}"), vis_points)
        if vis_reconstruct is not None: cv2.imwrite(os.path.join(output_dir, f"{name}_vis_digital_twin{ext}"), vis_reconstruct)
        
        if texte:
            txt_path = os.path.join(output_dir, f"{name}_texte.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(texte)
            print_success(f"Text report generated: {txt_path}")
            
            # Affichage "Beau" du texte dans la console
            lines = texte.split('\n')
            # On n'affiche que le début du texte pour ne pas spammer, ou tout si c'est raisonnable
            print("\n" + C.CYAN + "┌" + "─"*58 + "┐" + C.ENDC)
            print(f"{C.CYAN}│ {C.BOLD}EXTRACTED TEXT PREVIEW{C.ENDC}{C.CYAN}{' '*(56 - 22)} │{C.ENDC}")
            print(C.CYAN + "├" + "─"*58 + "┤" + C.ENDC)
            
            count_lines = 0
            for line in lines:
                if "RAPPORT D'EXPERTISE" in line: break # On coupe avant le rapport technique
                # Limite de largeur pour la console
                disp_line = line[:56]
                print(f"{C.CYAN}│{C.ENDC} {disp_line:<56} {C.CYAN}│{C.ENDC}")
                count_lines += 1
                if count_lines > 20: 
                    print(f"{C.CYAN}│{C.ENDC} {C.WARNING}... (Text truncated for display) ...{C.ENDC}{' '*20} {C.CYAN}│{C.ENDC}")
                    break
            print(C.CYAN + "└" + "─"*58 + "┘" + C.ENDC)


        # 4. FINAL DASHBOARD
        print("\n" + C.BOLD + C.BLUE + "╔══════════════════════════════════════════════════════╗" + C.ENDC)
        print(f"{C.BOLD + C.BLUE}║            COMPUTER VISION ANALYSIS REPORT           ║{C.ENDC}")
        print(C.BLUE + "╠══════════════════════════════════════════════════════╣" + C.ENDC)
        print_metric("Skew Angle", f"{metrics.get('skew',0):.3f}", "deg")
        print_metric("Image Sharpness", f"{metrics.get('sharpness',0):.1f}", "score")
        print_metric("Info Entropy", f"{metrics.get('entropy',0):.2f}", "bits")
        print(C.BLUE + "╟──────────────────────────────────────────────────────╢" + C.ENDC)
        print_metric("Detected Regions", metrics.get('regions_count', 0))
        print_metric("Text Lines", metrics.get('lines_count', 0))
        print_metric("Words Extracted", metrics.get('word_count', 0))
        print(C.BLUE + "╚══════════════════════════════════════════════════════╝" + C.ENDC)
        print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Nom de l'image dans images_entree ou chemin complet")
    args = parser.parse_args()
    main(args.image)
