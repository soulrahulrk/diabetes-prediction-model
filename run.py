#!/usr/bin/env python3
"""
Run script for the enhanced diabetes prediction application
"""

import subprocess
import sys
import os
import time

def clear_screen():
    """Clear the terminal screen"""
    os.system('cls' if os.name == 'nt' else 'clear')

def display_menu():
    """Display the main menu"""
    clear_screen()
    print("\n" + "=" * 80)
    print(" " * 25 + "DIABETES PREDICTION APPLICATION")
    print("=" * 80 + "\n")
    
    print("[1] Train enhanced model with new dataset")
    print("[2] Run improved application")
    print("[3] Exit\n")
    
    return input("Enter your choice (1-3): ")

def main():
    """Main function to run the application"""
    while True:
        choice = display_menu()
        
        if choice == '1':
            print("\nTraining enhanced model with new dataset...")
            subprocess.run([sys.executable, 'train_enhanced_model.py'])
            print("\nTraining complete.")
            input("\nPress Enter to continue...")
            
        elif choice == '2':
            print("\nRunning improved application...")
            print("\nStarting server at http://127.0.0.1:5000")
            print("Press Ctrl+C to stop the server\n")
            time.sleep(1)
            try:
                subprocess.run([sys.executable, 'improved_app.py'])
            except KeyboardInterrupt:
                print("\nServer stopped.")
            input("\nPress Enter to continue...")
            
        elif choice == '3':
            print("\nExiting application. Thank you!")
            break
        else:
            print("\nInvalid choice. Please try again.")
            time.sleep(1)

if __name__ == "__main__":
    main()
