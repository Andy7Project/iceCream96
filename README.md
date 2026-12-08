## **ℹ️ Overview**

ANDY-7 is an autonomous drone simulation project focused on visual target detection, tracking, and guidance.  Using Airsim, the project aims to develop a system that identifies and tracks targets, as well as navigate towards them.  This iteration focuses on targeting simple targets, specifically balloons, although this system could be adapted to track more complex targets like other drones.

If you want to learn more about the development and capabilities of our project, check out our website: [\[link\]](https://andy7project.github.io/Andy7Website/)

### **✍️ Authors**

Adrian Sherard: 

Matthew Martin: https\://github.com/MattMartinCS2026

Thomas McDaniel: https\://github.com/Asheseses

Sidharth Krishnan:

## **⬇️ Installation**

### **Prerequisites**

* **OS:** Windows  
* **Python:** 3.14+  
* **Unreal Engine:** 5.8  
* **Cosys-AirSim:** 3.5

**Building from source:**

* **Visual Studio:** 2026  
  * Game development with C++  
  * Desktop development with C++  
  * Unreal Engine integration tools (recommended)

### **Setup**

1. **Configure Cosys-AirSim.** Install Cosys-AirSim using the standalone executable or build from source. Use the default simulation environment or configure a custom Unreal Engine environment with the Cosys-AirSim plugin enabled.  
2. **Clone the repository.**

```sh
git clone https://github.com/Andy7Project/iceCream96
```

3. **Configure AirSim.** Copy `settings.json` into:

```
C:\Users\<User>\Documents\Airsim\
```

4. **Download the model weights.** Download the pretrained weights from [here](https://drive.google.com/file/d/1m9y-9-WzNvGOuu6xaumlgkaF_QSxWbc1/view) and place them in the same directory as `spot_and_report.py`.  
5. **Install Python dependencies.** Run:

```sh
pip install -r requirements.txt
```

## **🚀 Usage**

Launch your Cosys-AirSim simulation environment in Unreal Engine, then run:

```sh
python spot_and_report.py
```

ANDY-7 will execute its autonomous target detection, tracking, and guidance logic within the simulation.

### **Verification**

A successful setup should spawn a drone in the simulation environment and allow the Python script to connect to it.

If no vehicle spawns, verify that the Cosys-AirSim plugin is enabled and `settings.json` is configured correctly.
