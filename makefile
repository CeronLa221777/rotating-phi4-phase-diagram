CXX = g++
CXXFLAGS = -O3 -march=native -fopenmp -std=c++17 -Wall
INCLUDES = -I/usr/include/eigen3
LDFLAGS = -fopenmp

TARGET_CONV = phase_diagram_engine_convergence
TARGET_PHASE = phase_diagram_engine
QFT_OBJ = qft_physics.o

all: $(TARGET_CONV) $(TARGET_PHASE)

$(TARGET_CONV): convergence_main.o $(QFT_OBJ)
	$(CXX) $(LDFLAGS) -o $@ $^

$(TARGET_PHASE): main_phase_diagram.o $(QFT_OBJ)
	$(CXX) $(LDFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

run_conv: $(TARGET_CONV)
	./$(TARGET_CONV)

run_phase: $(TARGET_PHASE)
	./$(TARGET_PHASE)

plot_conv:
	python3 plot_results.py

plot_phase:
	python3 plot_phase_diagram.py

plot_land:
	python3 plot_landscape.py

clean:
	rm -f *.o $(TARGET_CONV) $(TARGET_PHASE)