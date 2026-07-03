from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class DeltaInfo(BaseModel):
    value: float
    direction: str
    isGood: bool

class KpiValue(BaseModel):
    value: float
    delta: DeltaInfo

class ChurnTrendItem(BaseModel):
    month: str
    rate: float

class SubscriptionDistributionItem(BaseModel):
    tier: str
    churned: int

class RiskBreakdown(BaseModel):
    high: int
    medium: int
    low: int

class BusinessMetrics(BaseModel):
    revenueAtRisk: float
    estimatedSavedRevenue: float
    campaignCost: float
    roi: float

class PerformanceAlert(BaseModel):
    title: str
    message: str

class DashboardMetricsResponse(BaseModel):
    totalCustomers: KpiValue
    churnRate: KpiValue
    modelAccuracy: KpiValue
    activeAlerts: KpiValue
    churnTrend: List[ChurnTrendItem]
    subscriptionDistribution: List[SubscriptionDistributionItem]
    riskBreakdown: RiskBreakdown
    businessMetrics: BusinessMetrics
    performanceAlert: PerformanceAlert

class CustomerInsight(BaseModel):
    id: str
    name: str
    email: str
    subscription: str
    churnProbability: float
    riskLevel: str
    tenureMonths: int
    monthlySpend: float

class CustomerInsightsResponse(BaseModel):
    customers: List[CustomerInsight]
    total: int
    total_all: int
    has_more: bool
    page: int
    limit: int

class RetrainingStatusResponse(BaseModel):
    status: str
    lastTraining: str
    currentVersion: str
    currentAccuracy: float
    history: List[Dict[str, Any]]
    availableTrainingData: int
    newDataSinceLastTrain: int
    dataQualityScore: float
    startedAt: Optional[str] = None
    completedAt: Optional[str] = None
    error: Optional[str] = None
    savedModel: Optional[str] = None
    savedVersionedModel: Optional[str] = None

class StartRetrainingRequest(BaseModel):
    iterations: Optional[int] = Field(None, description="Number of boosting iterations / estimators")
    maxDepth: Optional[int] = Field(None, description="Max depth of base trees")
    learningRate: Optional[float] = Field(None, description="Learning rate / shrinkage factor")
    algorithm: Optional[str] = Field(None, description="Target algorithm: 'XGBoost', 'RandomForest', 'ANN', 'VotingEnsemble', or 'StackingEnsemble'")
    tuningMethod: Optional[str] = Field(None, description="Tuning method: 'random', 'grid', 'bayesian', or 'none'")
    balanceMethod: Optional[str] = Field(None, description="Class balance method: 'smote', 'class_weight', or 'none'")

class StartRetrainingResponse(BaseModel):
    jobId: str
    status: str

class ThresholdCurveItem(BaseModel):
    threshold: float
    precision: float
    recall: float
    f1: float
    business_cost: float

class ThresholdAnalysisResponse(BaseModel):
    optimal_threshold: float
    threshold_curves: List[ThresholdCurveItem]
