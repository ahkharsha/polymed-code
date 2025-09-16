// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "../interfaces/IAuth.sol";
import "@openzeppelin/contracts/access/Ownable.sol";
import "@openzeppelin/contracts/token/ERC20/IERC20.sol";

contract DeFiLoanSC is Ownable {
    IAuth public authContract;
    IERC20 public token; // The token used for loans and staking (e.g., MATIC or a stablecoin)

    struct Loan {
        uint256 principal;
        uint256 repaidAmount;
        uint256 loanTimestamp;
        bool active;
    }

    struct Stake {
        uint256 amount;
        uint256 timestamp;
    }
    
    mapping(address => Loan) public loans;
    mapping(address => Stake) public stakes;
    
    // DAO-governable parameters
    uint256 public maxLoanAmount;
    uint256 public interestBps; // In basis points (e.g., 500 = 5%)
    uint256 public stakingAprBps;
    uint256 public loanCooldown;

    event LoanRequested(address indexed user, uint256 amount);
    event LoanRepaid(address indexed user, uint256 amount);
    event Staked(address indexed user, uint256 amount);
    event Unstaked(address indexed user, uint256 amount, uint256 rewards);

    constructor(address initialOwner, address _authAddr, address _tokenAddr) Ownable(initialOwner) {
        authContract = IAuth(_authAddr);
        token = IERC20(_tokenAddr);
        // Set initial values, can be changed by DAO
        maxLoanAmount = 500 * 10**18; // 500 tokens
        interestBps = 500; // 5%
        stakingAprBps = 1200; // 12%
        loanCooldown = 1 days;
    }

    function requestLoan(uint256 _amount) external {
        require(authContract.getRole(msg.sender) == IAuth.Role.PATIENT, "DeFi: Not a verified patient");
        require(!loans[msg.sender].active, "DeFi: Loan already active");
        require(_amount <= maxLoanAmount, "DeFi: Amount exceeds max loan");
        
        loans[msg.sender] = Loan({
            principal: _amount,
            repaidAmount: 0,
            loanTimestamp: block.timestamp,
            active: true
        });

        require(token.transfer(msg.sender, _amount), "DeFi: Transfer failed");
        emit LoanRequested(msg.sender, _amount);
    }

    function repayLoan() external {
        Loan storage loan = loans[msg.sender];
        require(loan.active, "DeFi: No active loan");
        
        uint256 interest = (loan.principal * interestBps) / 10000;
        uint256 totalOwed = loan.principal + interest;
        uint256 amountToRepay = totalOwed - loan.repaidAmount;

        require(token.transferFrom(msg.sender, address(this), amountToRepay), "DeFi: Repayment transfer failed");
        
        loan.repaidAmount += amountToRepay;
        if (loan.repaidAmount >= totalOwed) {
            loan.active = false;
        }
        emit LoanRepaid(msg.sender, amountToRepay);
    }

    function stake(uint256 _amount) external {
        require(_amount > 0, "DeFi: Cannot stake zero");
        stakes[msg.sender].amount += _amount;
        stakes[msg.sender].timestamp = block.timestamp;
        require(token.transferFrom(msg.sender, address(this), _amount), "DeFi: Stake transfer failed");
        emit Staked(msg.sender, _amount);
    }
    
    function unstake() external {
        Stake storage s = stakes[msg.sender];
        require(s.amount > 0, "DeFi: No funds staked");
        
        uint256 elapsedTime = block.timestamp - s.timestamp;
        uint256 rewards = (s.amount * stakingAprBps / 10000 * elapsedTime) / (365 days);
        uint256 totalToReturn = s.amount + rewards;
        
        delete stakes[msg.sender];
        
        require(token.transfer(msg.sender, totalToReturn), "DeFi: Unstake transfer failed");
        emit Unstaked(msg.sender, s.amount, rewards);
    }
    
    // --- Governance Functions ---
    function setMaxLoan(uint256 _amount) external onlyOwner { maxLoanAmount = _amount; }
    function setInterest(uint256 _bps) external onlyOwner { interestBps = _bps; }
    function setStakingApr(uint256 _bps) external onlyOwner { stakingAprBps = _bps; }
}