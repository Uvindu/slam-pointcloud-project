#pragma once
#include <vector>
#include <string>

struct Point3D {
    float x, y, z;
};

class PointCloud {
public:
    PointCloud();
    void addPoint(float x, float y, float z);
    const std::vector<Point3D>& getPoints() const;

    // New functionalities
    void filter(float minDist, float maxDist);
    void transform(float dx, float dy, float dz);
    void merge(const PointCloud& other);
    bool saveToFile(const std::string& filename) const;
    bool loadFromFile(const std::string& filename);

private:
    std::vector<Point3D> points_;
};
