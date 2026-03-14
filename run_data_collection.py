"""
Simple runner script to collect historical data from Binance, OKX, and Uniswap V3
"""

import asyncio
from historical_data_collector import main as collect_data
from data_comparison_analyzer import run_comprehensive_analysis
import glob
import os


def main():
    """Main runner function"""
    print("🚀 CRYPTO DATA COLLECTION & ANALYSIS PIPELINE")
    print("=" * 80)
    print("This script will:")
    print("1. 📊 Identify top 5 trading pairs by volume on each exchange")
    print("2. 📈 Collect 5 days of historical data")
    print("3. 🔍 Analyze price differences and arbitrage opportunities")
    print("4. 💾 Save all data and analysis results")
    print("")

    choice = input("Do you want to proceed? (y/n): ").lower().strip()
    if choice not in ["y", "yes"]:
        print("❌ Cancelled.")
        return

    print("\n🎯 Starting data collection...")

    try:
        # Run data collection
        asyncio.run(collect_data())

        print("\n🔍 Starting analysis...")

        # Find the most recent JSON file
        json_files = glob.glob("historical_data_complete_*.json")
        if json_files:
            latest_file = max(json_files, key=os.path.getctime)
            print(f"📂 Using data file: {latest_file}")

            # Run analysis
            run_comprehensive_analysis(latest_file)

            print("\n✅ PIPELINE COMPLETED SUCCESSFULLY!")
            print("\n📁 Files created:")

            # List all created files
            import glob
            from datetime import datetime

            # Get files created in the last few minutes
            recent_files = []
            current_time = datetime.now().timestamp()

            for pattern in [
                "historical_*.csv",
                "historical_*.json",
                "crypto_analysis_*.txt",
                "crypto_analysis_*.json",
            ]:
                for file in glob.glob(pattern):
                    file_time = os.path.getctime(file)
                    if current_time - file_time < 300:  # Last 5 minutes
                        recent_files.append(file)

            for file in sorted(recent_files):
                print(f"   📄 {file}")

        else:
            print("❌ No data files found. Collection may have failed.")

    except KeyboardInterrupt:
        print("\n⚠️ Collection cancelled by user.")
    except Exception as e:
        print(f"\n❌ Error during collection: {str(e)}")


if __name__ == "__main__":
    main()
